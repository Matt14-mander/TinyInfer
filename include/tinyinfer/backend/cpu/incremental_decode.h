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

struct LlamaOptions {
    std::int64_t capacity = 0;
    float rms_epsilon = 1e-5f;
    float rope_theta = 10000.f;
};

// Pre-norm decoder with vocabulary and widths inferred from named FP32 weights.
class DecoderPlan {
public:
    // Original single-block checkpoint with unprefixed weights and shared norm.
    explicit DecoderPlan(const Graph& weights);
    // Explicit checkpoints use layers.<index>.* weights and final_norm_scale.
    DecoderPlan(const Graph& weights, DecoderConfig config);
    // Same layer names, plus gate_weight and no learned position table.
    static DecoderPlan llama(const Graph& weights, DecoderConfig config, LlamaOptions options);
    // Maximum prompt rows per projection. Use 1 for the serial baseline.
    static constexpr std::int64_t default_chunk_size = 32;
    DecodeContext create_context(std::shared_ptr<Allocator> allocator = default_allocator(),
                                 std::int64_t chunk_size = default_chunk_size) const;
private:
    explicit DecoderPlan(std::shared_ptr<const DecoderWeights> weights);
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
    DecodeContext(std::shared_ptr<const DecoderWeights> weights, std::shared_ptr<Allocator> allocator,
                  std::int64_t chunk_size);
    Tensor append(const std::int32_t* tokens, std::size_t count);
    void forward_chunk(const std::int32_t* tokens, std::int64_t position, std::int64_t rows);
    std::shared_ptr<const DecoderWeights> weights_;
    // Each layer stores two [capacity, kv_heads * head_width] projections.
    struct Cache { Tensor keys, values; };
    std::vector<Cache> cache_;
    void attend(const Cache& cache, const Tensor& query, Tensor& mixed, std::int64_t visible);
    // Per-sequence scratch. Only the active prefix of each attention row is used.
    Tensor input_, normalized_, projection_, residual_;
    Tensor scores_, probabilities_, up_, activated_;
    std::size_t length_ = 0, projected_rows_ = 0;
};

}  // namespace tinyinfer::cpu
