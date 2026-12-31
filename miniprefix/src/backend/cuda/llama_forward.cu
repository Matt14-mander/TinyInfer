#include "attention.cuh"
#include "llama_forward.h"
#include "llama_kernels.cuh"
#include <cmath>
#include <cuda_bf16.h>
#include <optional>
#include <stdexcept>

namespace miniprefix::cuda_detail {
template <class Scalar>
void LlamaForward<Scalar>::upload_parameter(Allocation& destination,
                                            const tinyinfer::Tensor& input,
                                            RunnerStats& stats) {
    std::optional<tinyinfer::Tensor> packed;
    if (!input.is_contiguous())
        packed.emplace(input);
    const auto& data = packed ? *packed : input;
    const auto bytes = data.numel() * sizeof(Scalar);
    const float* source = data.data<float>();
    const void* payload = source;
    std::vector<Scalar> converted;
    if constexpr (mixed) {
        converted.resize(data.numel());
        for (std::size_t i = 0; i < data.numel(); ++i) {
            converted[i] = static_cast<Scalar>(source[i]);
            if (!std::isfinite(static_cast<float>(converted[i])))
                throw std::invalid_argument("weight outside selected CUDA precision range");
        }
        payload = converted.data();
    }
    destination.ensure(bytes, stats);
    check(
        cudaMemcpyAsync(
            destination.data, payload, bytes, cudaMemcpyHostToDevice, buffers_.execution.stream()),
        "upload weights");
    buffers_.execution.synchronize("weight upload completion");
    stats.weight_uploaded_bytes += bytes;
    stats.device_weight_bytes += bytes;
}

template <class Scalar>
void LlamaForward<Scalar>::upload_weights(const ModelWeights& weights, RunnerStats& stats) {
    const auto& embedding = weights.get("model.embed_tokens.weight");
    upload_parameter(embedding_, embedding, stats);
    upload_parameter(final_norm_, weights.get("model.norm.weight"), stats);
    if (config_.tied) {
        // Transpose a view so only the final upload layout needs materializing.
        auto head = embedding.is_contiguous() ? embedding.view(embedding.shape())
                                              : tinyinfer::Tensor(embedding);
        head.transpose(0, 1);
        upload_parameter(lm_head_, head, stats);
    } else {
        upload_parameter(lm_head_, weights.get("lm_head.weight"), stats);
    }
    for (int l = 0; l < config_.layers; ++l) {
        auto& layer = layers_[l];
        const auto prefix = "model.layers." + std::to_string(l) + ".";
        upload_parameter(layer.input_norm, weights.get(prefix + "input_layernorm.weight"), stats);
        upload_parameter(layer.post_attention_norm,
                         weights.get(prefix + "post_attention_layernorm.weight"),
                         stats);
        upload_parameter(layer.q, weights.get(prefix + "self_attn.q_proj.weight"), stats);
        upload_parameter(layer.k, weights.get(prefix + "self_attn.k_proj.weight"), stats);
        upload_parameter(layer.v, weights.get(prefix + "self_attn.v_proj.weight"), stats);
        upload_parameter(layer.o, weights.get(prefix + "self_attn.o_proj.weight"), stats);
        upload_parameter(layer.gate, weights.get(prefix + "mlp.gate_proj.weight"), stats);
        upload_parameter(layer.up, weights.get(prefix + "mlp.up_proj.weight"), stats);
        upload_parameter(layer.down, weights.get(prefix + "mlp.down_proj.weight"), stats);
    }
}

template <class Scalar>
void LlamaForward<Scalar>::linear(const Allocation& x,
                                  const Allocation& weight,
                                  Allocation& out,
                                  int rows,
                                  int inner,
                                  int columns) {
    const float alpha = 1, beta = 0;
    // Row-major X * W is column-major W^T * X^T. No per-projection cast kernels.
    if constexpr (mixed) {
        constexpr auto dtype = std::is_same_v<Scalar, __half> ? CUDA_R_16F : CUDA_R_16BF;
        blas(cublasGemmEx(buffers_.execution.handle(),
                          CUBLAS_OP_N,
                          CUBLAS_OP_N,
                          columns,
                          rows,
                          inner,
                          &alpha,
                          weight.data,
                          dtype,
                          columns,
                          x.data,
                          dtype,
                          inner,
                          &beta,
                          out.data,
                          CUDA_R_32F,
                          columns,
                          CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT));
    } else {
        blas(cublasSgemm(buffers_.execution.handle(),
                         CUBLAS_OP_N,
                         CUBLAS_OP_N,
                         columns,
                         rows,
                         inner,
                         &alpha,
                         weight.data,
                         columns,
                         x.data,
                         inner,
                         &beta,
                         out.data,
                         columns));
    }
}

template <class Scalar>
void LlamaForward<Scalar>::run(int n, int start, const int* table, bool batch, int outputs) {
    const auto& c = config_;
    auto& workspace = buffers_.workspace;
    const auto* positions =
        batch ? reinterpret_cast<const int*>(workspace.positions.data) : nullptr;
    const auto* tables =
        batch ? reinterpret_cast<const int* const*>(workspace.tables.data) : nullptr;
    embedding_kernel<<<(n * c.hidden + 255) / 256, 256, 0, buffers_.execution.stream()>>>(
        workspace.x.data,
        embedding_.as<Scalar>(),
        reinterpret_cast<int*>(workspace.tokens.data),
        n,
        c.hidden);
    for (int l = 0; l < c.layers; ++l) {
        const auto& layer = layers_[l];
        // MLP output from the previous layer is still in projection.
        if (l == 0)
            rms_kernel<false>
                <<<n, 256, 0, buffers_.execution.stream()>>>(workspace.x.data,
                                                             layer.input_norm.template as<Scalar>(),
                                                             workspace.norm.as<Scalar>(),
                                                             c.hidden,
                                                             c.rms_epsilon);
        else
            rms_kernel<true>
                <<<n, 256, 0, buffers_.execution.stream()>>>(workspace.x.data,
                                                             layer.input_norm.template as<Scalar>(),
                                                             workspace.norm.as<Scalar>(),
                                                             c.hidden,
                                                             c.rms_epsilon,
                                                             nullptr,
                                                             workspace.projection.data);
        linear(workspace.norm, layer.q, workspace.q, n, c.hidden, c.hidden);
        linear(workspace.norm, layer.k, workspace.k, n, c.hidden, c.kv_width());
        linear(workspace.norm, layer.v, workspace.v, n, c.hidden, c.kv_width());
        rope_kernel<<<(n * c.heads * c.head_dimension() / 2 + 255) / 256,
                      256,
                      0,
                      buffers_.execution.stream()>>>(
            workspace.q.data, n, c.heads, c.head_dimension(), start, c.rope_theta, positions);
        rope_kernel<<<(n * c.kv_width() / 2 + 255) / 256, 256, 0, buffers_.execution.stream()>>>(
            workspace.k.data, n, c.kv_heads, c.head_dimension(), start, c.rope_theta, positions);
        append_kernel<<<(n * c.kv_width() + 255) / 256, 256, 0, buffers_.execution.stream()>>>(
            workspace.k.data,
            workspace.v.data,
            buffers_.keys.as<Kv>(),
            buffers_.values.as<Kv>(),
            table,
            n,
            c.kv_width(),
            start,
            l,
            c.layers,
            block_tokens_,
            positions,
            tables);
        cuda_detail::launch_attention(n,
                                      buffers_.execution.stream(),
                                      workspace.q.data,
                                      buffers_.keys.as<Kv>(),
                                      buffers_.values.as<Kv>(),
                                      workspace.attention.as<Scalar>(),
                                      table,
                                      c.heads,
                                      c.kv_heads,
                                      c.head_dimension(),
                                      start,
                                      l,
                                      c.layers,
                                      block_tokens_,
                                      positions,
                                      tables);
        linear(workspace.attention, layer.o, workspace.projection, n, c.hidden, c.hidden);
        rms_kernel<true><<<n, 256, 0, buffers_.execution.stream()>>>(
            workspace.x.data,
            layer.post_attention_norm.template as<Scalar>(),
            workspace.norm.as<Scalar>(),
            c.hidden,
            c.rms_epsilon,
            nullptr,
            workspace.projection.data);
        linear(workspace.norm, layer.gate, workspace.gate, n, c.hidden, c.intermediate);
        linear(workspace.norm, layer.up, workspace.up, n, c.hidden, c.intermediate);
        // norm is dead after the two projections. Half inputs cannot alias
        // a float output in-place because different threads would overlap.
        auto& down_input = mixed ? workspace.norm : workspace.gate;
        swiglu_kernel<<<(n * c.intermediate + 255) / 256, 256, 0, buffers_.execution.stream()>>>(
            workspace.gate.data, workspace.up.data, down_input.as<Scalar>(), n * c.intermediate);
        linear(down_input, layer.down, workspace.projection, n, c.intermediate, c.hidden);
    }
    const int* last_rows =
        batch && outputs != n ? reinterpret_cast<const int*>(workspace.last_rows.data) : nullptr;
    // Only chunk-final rows are consumed by the head. KV for all input rows
    // was already written before this final residual addition.
    const auto offset = batch ? std::size_t(0) : std::size_t(n - 1) * c.hidden;
    rms_kernel<true>
        <<<outputs, 256, 0, buffers_.execution.stream()>>>(workspace.x.data + offset,
                                                           final_norm_.as<Scalar>(),
                                                           workspace.norm.as<Scalar>(),
                                                           c.hidden,
                                                           c.rms_epsilon,
                                                           last_rows,
                                                           workspace.projection.data + offset);
    linear(workspace.norm, lm_head_, workspace.logits, outputs, c.hidden, c.vocabulary);
    check(cudaGetLastError(), "model kernel launch");
}

void launch_greedy(
    const float* logits, int vocabulary, TokenId* ids, int outputs, cudaStream_t stream) {
    greedy_kernel<<<outputs, 256, 0, stream>>>(logits, vocabulary, ids);
    check(cudaGetLastError(), "greedy kernel launch");
}

template class LlamaForward<float>;
template class LlamaForward<__half>;
template class LlamaForward<__nv_bfloat16>;
} // namespace miniprefix::cuda_detail
