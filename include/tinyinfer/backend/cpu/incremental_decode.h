#pragma once

#include "tinyinfer/model/model.h"

#include <optional>

namespace tinyinfer::cpu {

struct DecoderWeights;
class DecodeContext;

struct DecoderConfig {
    std::int64_t heads;
    std::int64_t layers;
    // Omitted = MHA. A positive divisor of heads selects grouped KV (1 = MQA).
    std::optional<std::int64_t> kv_heads = std::nullopt;
};

// Pre-norm ReLU decoder with learned absolute positions.
// Infers vocabulary, hidden/FFN widths and capacity from named FP32 weights.
class DecoderPlan {
public:
    // Original single-block checkpoint with unprefixed weights and shared norm.
    explicit DecoderPlan(const Graph& weights);
    // Explicit checkpoints use layers.<index>.* weights and final_norm_scale.
    DecoderPlan(const Graph& weights, DecoderConfig config);
    DecodeContext create_context(std::shared_ptr<Allocator> allocator = default_allocator()) const;
private:
    std::shared_ptr<const DecoderWeights> weights_;
};

// One synchronous sequence. Returned logits are independent [vocabulary] tensors.
class DecodeContext {
public:
    DecodeContext(const DecodeContext&) = delete;
    DecodeContext& operator=(const DecodeContext&) = delete;
    Tensor prefill(const std::vector<std::int32_t>& tokens);
    Tensor decode(std::int32_t token);
    void reset() noexcept { length_ = 0; }
    std::size_t length() const noexcept { return length_; }
    // Cumulative per-layer K/V row pairs projected, including staged work in failed calls.
    std::size_t projected_rows() const noexcept { return projected_rows_; }
private:
    friend class DecoderPlan;
    DecodeContext(std::shared_ptr<const DecoderWeights> weights, std::shared_ptr<Allocator> allocator);
    Tensor append(const std::int32_t* tokens, std::size_t count);
    void step(std::int32_t token, std::int64_t position);
    std::shared_ptr<const DecoderWeights> weights_;
    // Each layer stores two [capacity, kv_heads * head_width] projections.
    struct Cache { Tensor keys, values; };
    std::vector<Cache> cache_;
    // Per-sequence scratch. Only the active prefix of each attention row is used.
    Tensor input_, normalized_, projection_, residual_;
    Tensor scores_, probabilities_, up_, activated_;
    std::size_t length_ = 0, projected_rows_ = 0;
};

}  // namespace tinyinfer::cpu
