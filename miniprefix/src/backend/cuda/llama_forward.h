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

    void upload_weights(const ModelWeights& weights, RunnerStats& stats);
    void run(int rows, int start, const int* table, bool batch, int outputs);

private:
    const ModelConfig& config_;
    ForwardBuffers& buffers_;
    const int block_tokens_;
    // Resolve checkpoint names once. Each layer owns its device buffers for the runner lifetime.
    struct LayerWeights {
        Allocation input_norm, post_attention_norm;
        Allocation q, k, v, o;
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
                int columns);
};
void launch_greedy(
    const float* logits, int vocabulary, TokenId* ids, int outputs, cudaStream_t stream);
} // namespace miniprefix::cuda_detail
