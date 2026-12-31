#pragma once
#include "miniprefix/model.h"
#include "resources.h"
#include <cuda_fp16.h>
#include <type_traits>
#include <vector>

namespace miniprefix::cuda_detail {
// Runner-owned buffers. Graphs must be destroyed before these resources.
struct ForwardBuffers {
    StreamBlas execution;
    Allocation keys, values;
    Workspace workspace;
};

// Matrix inputs and resident weights use Scalar. Keep the residual stream,
// RoPE, attention reductions and GEMM outputs in FP32 in all three modes.
template <class Scalar> class LlamaForward {
public:
    static constexpr bool mixed = !std::is_same_v<Scalar, float>;
    using Kv = std::conditional_t<mixed, __half, float>;

    LlamaForward(const ModelConfig& config, ForwardBuffers& buffers, int block_tokens)
        : config_(config), buffers_(buffers), block_tokens_(block_tokens), layers_(config.layers) {}

    template <class Source> void upload_weights(Source& weights, RunnerStats& stats) {
        upload_parameter(embedding_, weights.get("model.embed_tokens.weight"), stats);
        upload_parameter(final_norm_, weights.get("model.norm.weight"), stats);
        if (!config_.tied)
            upload_parameter(lm_head_, weights.get("lm_head.weight"), stats);
        for (int l = 0; l < config_.layers; ++l) {
            auto& layer = layers_[l];
            const auto prefix = "model.layers." + std::to_string(l) + ".";
            auto upload = [&](Allocation& target, const char* suffix) {
                upload_parameter(target, weights.get(prefix + suffix), stats);
            };
            upload(layer.input_norm, "input_layernorm.weight");
            upload(layer.post_attention_norm, "post_attention_layernorm.weight");
            upload(layer.q, "self_attn.q_proj.weight");
            upload(layer.k, "self_attn.k_proj.weight");
            upload(layer.v, "self_attn.v_proj.weight");
            if (config_.qkv_bias) {
                upload(layer.q_bias, "self_attn.q_proj.bias");
                upload(layer.k_bias, "self_attn.k_proj.bias");
                upload(layer.v_bias, "self_attn.v_proj.bias");
            }
            upload(layer.o, "self_attn.o_proj.weight");
            upload(layer.gate, "mlp.gate_proj.weight");
            upload(layer.up, "mlp.up_proj.weight");
            upload(layer.down, "mlp.down_proj.weight");
        }
    }
    void run(int rows, int start, const int* table, bool batch, int outputs);

private:
    const ModelConfig& config_;
    ForwardBuffers& buffers_;
    const int block_tokens_;
    // Resolve checkpoint names once. Each layer owns its device buffers for the runner lifetime.
    struct LayerWeights {
        Allocation input_norm, post_attention_norm;
        Allocation q, k, v, o;
        Allocation q_bias, k_bias, v_bias;
        Allocation gate, up, down;
    };
    Allocation embedding_, final_norm_, lm_head_;
    std::vector<LayerWeights> layers_;

    void
    upload_parameter(Allocation& destination, const tinyinfer::Tensor& input, RunnerStats& stats);
    void linear(const Allocation& x,
                const Allocation& weight,
                Allocation& out,
                int rows,
                int inner,
                int columns,
                bool transpose_weight = false);
};
void launch_greedy(
    const float* logits, int vocabulary, TokenId* ids, int outputs, cudaStream_t stream);
} // namespace miniprefix::cuda_detail
