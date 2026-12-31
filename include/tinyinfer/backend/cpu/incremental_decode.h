#pragma once

#include "tinyinfer/backend/cpu/decoder_kv.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/backend/cpu/projection_scheduler.h"
#include "tinyinfer/backend/cpu/thread_pool.h"
#include "tinyinfer/model/model.h"

#include <array>
#include <optional>
#include <vector>

namespace tinyinfer::cpu {

struct DecoderWeights;
class DecodeContext;
class DecodeBatchWorkspace;
struct DecodeBatchRow;
struct PrefillBatchChunk;

struct DecoderConfig {
    std::int64_t heads;
    std::int64_t layers;
    // Omitted = MHA. A positive divisor of heads selects grouped KV (1 = MQA).
    std::optional<std::int64_t> kv_heads = std::nullopt;
};

// Shared by Int8Panel64 and experimental Int4K4. The embedding stays FP32 in both modes.
struct Int8Options {
    std::size_t group_size = PackedMatMulRhs::quant_group;
    bool fp32_head = false;
};

using LayerPrecision = std::array<bool, static_cast<std::size_t>(Projection::Head)>;

// Int4K4 only. Overrides retain the same group size and A8 workspace.
struct Int4Overrides {
    bool int8_head = false;
    bool int8_attention = false; // Q, K, V and output projections.
    // Optional per-layer masks in Projection order through Down, additive to int8_attention.
    std::vector<LayerPrecision> int8_layers{};
    // Includes scales and LM head, excludes the FP32 embedding, norms and runtime state.
    std::optional<std::size_t> max_packed_bytes{};
};

struct LlamaOptions {
    std::int64_t capacity = 0;
    float rms_epsilon = 1e-5f;
    float rope_theta = 10000.f;
    WeightLayout layout = WeightLayout::RowMajor;
    Int8Options int8{};
    Int4Overrides int4{};
    bool qkv_bias = false;
};

// Plan-wide counters for first use of dense groups, including the output head.
struct WarmupStats {
    std::size_t validated = 0, waits = 0, window = 0, peak_window = 0;
    std::uint64_t wait_ns = 0;
    // AsyncCost only. Excludes the head, queueing and foreground waits.
    std::uint64_t compute_ns = 0, check_ns = 0;
    std::size_t samples = 0, window_sum = 0;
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
    // Effective token limit, which may be lower than the checkpoint limit.
    std::int64_t context_limit() const noexcept;
    std::int64_t vocabulary_size() const noexcept;
    DecoderKvLayout kv_layout() const noexcept;
    // Default FP32 K and V payload per context, excluding scratch and allocator overhead.
    std::size_t dense_kv_bytes() const;
    std::size_t packed_weight_bytes() const noexcept;
    // Physical codes and scales, summed over all layers in Projection order.
    std::array<std::size_t, static_cast<std::size_t>(Projection::Count)>
    projection_bytes() const noexcept;
    // Only reports the Int8Panel64 format, not Int4K4.
    std::optional<Int8Options> int8_options() const noexcept;
    // One-way preparation before sharing the plan or creating contexts.
    // Subsequent contexts use W8A8 automatically, including the scalar fallback.
    void preinterleave_w8a8();
    bool preinterleaved() const noexcept;
    bool memory_mapped() const noexcept;
    WarmupStats warmup_stats() const;
    DecodeContext create_context(std::shared_ptr<Allocator> allocator = default_allocator(),
                                 std::int64_t chunk_size = default_chunk_size) const;
    DecodeContext create_context_with_kv(std::unique_ptr<DecoderKvStorage> storage,
                                         std::shared_ptr<Allocator> allocator = default_allocator(),
                                         std::int64_t chunk_size = default_chunk_size) const;

private:
    friend class PackedCheckpoint;
    friend class Int4Probe;
    explicit DecoderPlan(std::shared_ptr<DecoderWeights> weights);
    std::shared_ptr<DecoderWeights> weights_;
};

// Per-call CPU wall time in nanoseconds. softmax_ns is included in attention_ns.
// Pass an output pointer to enable measurement. Published only on success.
struct DecodeProfile {
    std::uint64_t embedding_ns = 0, norm_ns = 0, qkv_ns = 0, rope_ns = 0;
    std::uint64_t attention_ns = 0, softmax_ns = 0, output_ns = 0, residual_ns = 0;
    std::uint64_t up_gate_ns = 0, activation_ns = 0, down_ns = 0;
    // Exclusive KV destination setup and batch scatter. Direct projection writes
    // into a serial KV destination remain part of QKV.
    std::uint64_t kv_write_ns = 0;
    std::uint64_t logits_alloc_ns = 0, head_ns = 0, validate_ns = 0;
    std::size_t chunks = 0, layer_batches = 0;
    std::size_t attention_threads = 1;        // Largest team requested for any layer.
    std::size_t activation_quantizations = 0; // Included in the corresponding projection timings.
    std::uint64_t quantize_ns = 0; // Subset of projection timings, like softmax_ns in attention_ns.
    // Subsets of qkv_ns and up_gate_ns, excluding activation quantization.
    std::uint64_t joint_qkv_ns = 0, joint_up_gate_ns = 0;
    std::size_t joint_groups = 0;
    // W8A8 or W4A8 projection calls only, including dispatch but excluding activation conversion.
    std::array<std::uint64_t, static_cast<std::size_t>(Projection::Count)> projection_ns{};
};

// Exclusive layer slots, plus embedding, final norm and head outside the stack.
// Joint projections report group wall time. Disable joint dispatch for isolated timings.
struct DecodeBatchProfile {
    DecodeProfile outer;
    std::vector<DecodeProfile> layers;
    DecodeTeams teams{};
    // Ragged Prefill only. Request i occupies [offsets[i], offsets[i+1]).
    std::vector<std::size_t> offsets;
};

// Joint uses one column space per QKV or Gate/Up group. Balanced also
// splits tail panels across rows (opt-in, sensitive to worker skew).
// Separate preserves the earlier projection-by-projection control.
enum class PrefillDispatch { Separate, Joint, Balanced };

// Shared defaults for direct decoder calls and Dense/Paged MiniPrefix runners.
// Parallelism still requires eligible work and a multi-thread pool.
struct PrefillPolicy {
    bool parallel_attention = true;
    bool optimize_operators = true;
    W8A8Tile ffn_tile = W8A8Tile::Auto;
    PrefillDispatch dispatch = PrefillDispatch::Joint;
};
inline constexpr PrefillPolicy default_prefill_policy{};

enum class AppendMode { Prefill, Decode };

// One synchronous sequence. Returned logits are independent [vocabulary] tensors.
class DecodeContext {
public:
    // Set between calls. A null pool preserves single-thread execution.
    void set_thread_pool(std::shared_ptr<ThreadPool> pool) noexcept;
    // Opt in after setting the matching pool. Passing null or replacing the
    // pool clears the automatic decisions. Reset keeps them.
    void set_projection_scheduler(std::shared_ptr<const ProjectionScheduler> scheduler);
    // Nonzero entries take precedence. In a joint group any manual entry
    // overrides the automatic group. All zeros restore automatic or legacy.
    void set_decode_teams(DecodeTeams teams) noexcept;
    const DecodeTeams& decode_teams() const noexcept {
        return decode_teams_;
    }
    // W8A8 or W4A8 decode with a pool. Each group shares its largest effective team.
    void enable_joint_decode(bool enabled = true) noexcept;
    // Disable to compare with the row-serial attention path.
    void enable_parallel_attention(bool enabled = true) noexcept {
        parallel_attention_ = enabled;
    }
    // Select the packed GEMM baseline for paired measurements.
    void enable_gemv(bool enabled) noexcept {
        use_gemv_ = enabled;
    }
    void enable_prefill_gemm(bool enabled) noexcept {
        use_prefill_gemm_ = enabled;
    }
    void enable_short_prefill(bool enabled) noexcept {
        use_short_prefill_ = enabled;
    }
    // INT8 contexts can opt into dynamic A8. Int4K4 always uses this workspace.
    // Reset retains scratch.
    void enable_w8a8(bool enabled = true, W8A8Kernel kernel = W8A8Kernel::Auto);
    std::optional<W8A8Kernel> w8a8_kernel() const noexcept {
        if (w8a8_)
            return w8a8_->kernel();
        return std::nullopt;
    }
    std::size_t w8a8_workspace_bytes() const {
        return w8a8_ ? w8a8_->size_bytes() : 0;
    }
    DecodeContext(const DecodeContext&) = delete;
    DecodeContext& operator=(const DecodeContext&) = delete;
    // One transaction across all internal chunks. Return only the final logits.
    // Auto: a single token after a committed prefix is Decode, otherwise Prefill.
    // Explicit Prefill also accepts one-token continuations. Decode requires
    // a prefix and exactly one token. Failure preserves committed KV and profile.
    Tensor append(const std::vector<std::int32_t>& tokens, DecodeProfile* profile = nullptr);
    Tensor append(const std::vector<std::int32_t>& tokens,
                  AppendMode mode,
                  DecodeProfile* profile = nullptr);
    // Legacy prefill remains initial-only.
    Tensor prefill(const std::vector<std::int32_t>& tokens, DecodeProfile* profile = nullptr);
    Tensor decode(std::int32_t token, DecodeProfile* profile = nullptr);
    // Adopt only rows held by this context's store after a cache hit or fork.
    std::size_t restore_prefix();
    void reset() noexcept {
        kv_->reset();
        length_ = 0;
    }
    std::size_t length() const noexcept {
        return length_;
    }
    // Cumulative per-layer K/V row pairs projected, including staged work in failed calls.
    std::size_t projected_rows() const noexcept {
        return projected_rows_;
    }

private:
    friend class DecoderPlan;
    friend class DecodeBatchWorkspace;
    DecodeContext(std::shared_ptr<const DecoderWeights> weights,
                  std::shared_ptr<Allocator> allocator,
                  std::int64_t chunk_size,
                  std::unique_ptr<DecoderKvStorage> storage);
    Tensor append_impl(const std::int32_t* tokens,
                       std::size_t count,
                       AppendMode mode,
                       DecodeProfile* profile);
    struct Batch {
        DecodeBatchWorkspace& scratch;
        const DecodeBatchRow* items;
        DecodeTeams teams;
        const PrefillBatchChunk* chunks = nullptr;
        PrefillPolicy policy = default_prefill_policy;
    };
    DecodeTeams batch_teams(std::size_t rows) const noexcept;
    void project_logits(const Tensor& last,
                        Tensor& row,
                        AppendMode mode,
                        DecodeProfile* active,
                        Batch* batch = nullptr);
    void forward_chunk(DecodeContext& sequence,
                       const std::int32_t* tokens,
                       std::int64_t position,
                       std::int64_t rows,
                       AppendMode mode,
                       DecodeProfile* profile,
                       Batch* batch = nullptr,
                       DecodeBatchProfile* trace = nullptr);
    std::shared_ptr<const DecoderWeights> weights_;
    std::unique_ptr<DecoderKvStorage> kv_;
    void attend(const DecoderKvRows& prefix,
                const Tensor& query,
                Tensor& mixed,
                std::int64_t visible,
                DecodeProfile* profile);
    void attend_segments(DecoderKvSegments spans,
                         const Tensor& query,
                         Tensor& mixed,
                         std::int64_t visible,
                         DecodeProfile* profile);
    struct AttentionWorkspace {
        struct Row {
            std::vector<DecoderKvSegment> spans;
            std::int64_t visible = 0;
        };
        std::vector<Row> rows;
        // One entry per packed query token. KV descriptors stay per request.
        struct Query {
            std::size_t request, row;
            std::int64_t visible;
        };
        std::vector<Query> queries;
        Tensor scores;
        std::vector<std::uint64_t> softmax_ns;
        // Rebuilt per forward. Decode indexes by request, Prefill by position
        // in a compact window or by packed token index for sparse histories.
        std::vector<float> rotary;
    };
    bool parallel_attention_ = true;
    AttentionWorkspace attention_;
    void attend_parallel(AttentionWorkspace& scratch,
                         const Tensor& queries,
                         Tensor& output,
                         std::size_t team,
                         DecodeProfile* profile,
                         bool prefill);
    // Per-sequence scratch. Only the active prefix of each attention row is used.
    Tensor input_, normalized_, projection_, residual_;
    Tensor scores_, probabilities_, up_, activated_;
    std::optional<W8A8Workspace> w8a8_;
    void resolve_teams() noexcept;
    std::shared_ptr<const ProjectionScheduler> scheduler_;
    ProjectionScheduler::Decisions decisions_{};
    DecodeTeams manual_{}, decode_teams_{};
    bool joint_decode_ = false;
    void project_w8a8(W8A8Workspace& activations,
                      Projection projection,
                      const PackedMatMulRhs& weights,
                      Tensor& output,
                      std::size_t team,
                      DecodeProfile* profile,
                      W8A8Tile tile = W8A8Tile::Baseline,
                      bool balance = false);
    std::size_t length_ = 0, projected_rows_ = 0;
    bool use_gemv_ = true;
    bool use_prefill_gemm_ = true;
    bool use_short_prefill_ = true;
    std::shared_ptr<ThreadPool> pool_;
};

// Ordered, synchronous single-token rows. All contexts must use one plan
// and execution configuration. No length is published until all logits pass.
struct DecodeBatchRow {
    DecodeContext* context;
    std::int32_t token;
};

// Each synchronous chunk borrows a contiguous suffix of one distinct context.
struct PrefillBatchChunk {
    DecodeContext* context;
    const std::int32_t* tokens;
    std::size_t count;
};

class DecodeBatchWorkspace {
public:
    // Borrowed row-major [rows.size(), vocabulary] data, valid until next call.
    // Optional trace is replaced only after successful commit.
    const float* decode(const std::vector<DecodeBatchRow>& rows,
                        DecodeBatchProfile* trace = nullptr);
    // Layer-major W8A8 Prefill. Returns one borrowed final logit row per
    // request in input order. Shares scratch and invalidation rules with decode.
    const float* prefill(const std::vector<PrefillBatchChunk>& chunks,
                         DecodeBatchProfile* trace = nullptr,
                         bool parallel_attention = default_prefill_policy.parallel_attention,
                         bool optimize_prefill = default_prefill_policy.optimize_operators,
                         W8A8Tile ffn_tile = default_prefill_policy.ffn_tile,
                         PrefillDispatch dispatch = default_prefill_policy.dispatch);
    std::size_t capacity() const noexcept {
        return capacity_;
    }

private:
    friend class DecodeContext;
    void ensure(DecodeContext& executor, std::size_t tokens, std::size_t requests, bool gemm);
    std::vector<std::size_t> offsets_;
    std::vector<std::int32_t> tokens_;
    DecodeContext::AttentionWorkspace attention_;
    Tensor hidden_, logits_;
    // Layer-major scratch grows independently of the sequence prefill chunk limit.
    Tensor input_, projection_, residual_, up_, activated_, keys_, values_;
    std::optional<W8A8Workspace> activations_;
    std::weak_ptr<const DecoderWeights> plan_;
    std::size_t capacity_ = 0;
};

} // namespace tinyinfer::cpu
