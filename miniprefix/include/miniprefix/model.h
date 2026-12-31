#pragma once
#include "kv_manager.h"
#include "request.h"
#include "scheduler.h"
#include "tinyinfer/model/mpfx.h"
#include <memory>
#include <variant>

namespace tinyinfer::cpu {
class ThreadPool;
}

namespace miniprefix {
using tinyinfer::mpfx::ModelConfig;
using tinyinfer::mpfx::ModelWeights;
struct RunnerStats {
    std::size_t live_sequences = 0, live_kv_bytes = 0, peak_kv_bytes = 0;
    // Cumulative committed input tokens, excluding reused KV and rolled-back appends.
    std::size_t forward_tokens = 0;
    std::size_t device_weight_bytes = 0, weight_uploaded_bytes = 0, token_uploaded_bytes = 0;
    std::size_t kv_uploaded_bytes = 0, logits_downloaded_bytes = 0, device_allocations = 0;
    std::size_t device_workspace_bytes = 0;
    std::size_t kv_block_tokens = 0, kv_total_blocks = 0, kv_live_blocks = 0, kv_peak_blocks = 0;
    std::size_t kv_reserved_bytes = 0, block_table_uploaded_bytes = 0, block_table_device_bytes = 0;
    std::size_t prefix_cache_capacity = 0, kv_cached_blocks = 0, kv_cache_only_blocks = 0;
    std::size_t prefix_hits = 0, prefix_misses = 0, prefix_reused_tokens = 0, prefix_evictions = 0;
    // Preserve the original field order/layout and map common metadata once.
    void update_kv_stats(const KvStats& stats);
};
struct ExecutionStats {
    std::uint64_t forwards = 0, forward_download_ns = 0, host_forward_ns = 0, stream_forward_ns = 0;
    std::uint64_t admission_plan_ns = 0; // Filled by Engine.
    // Independent of event timing. Launches include the first run of each captured graph.
    std::uint64_t graph_captures = 0, graph_launches = 0;
};
struct DecodeBatchStats {
    std::size_t batches = 0, rows = 0, fallbacks = 0;
};
struct PrefillBatchStats {
    std::size_t prefill_batches = 0, mixed_batches = 0, prefill_tokens = 0, decode_tokens = 0,
                fallbacks = 0;
};
// Reference runners return logits; accelerated generation can return the selected ID.
using GenerationResult = std::variant<TokenId, std::vector<float>>;
class ModelRunner {
public:
    virtual ~ModelRunner() = default;
    virtual const ModelConfig& config() const = 0;
    // Fixed per-sequence token limit of this runner, possibly below model context.
    // This is independent of the shared KV pool's available page count.
    virtual int context_limit() const = 0;
    // Unbounded/reference runners may use the default; bounded runners must reserve.
    virtual KvAdmission reserve_request(const RequestId&, std::size_t) {
        return KvAdmission::Ready;
    }
    virtual KvAdmission
    reserve_request(const RequestId& id, std::size_t tokens, const std::vector<TokenId>&) {
        return reserve_request(id, tokens);
    }
    virtual void release_reservation(const RequestId&) noexcept {}
    virtual void create(const RequestId&) = 0;
    // Share committed history, including a partial tail, into an existing empty target.
    virtual void fork_sequence(const RequestId&, const RequestId&) {
        throw std::logic_error("fork unsupported");
    }
    virtual std::size_t reuse_prefix(const RequestId&, const std::vector<TokenId>&) {
        return 0;
    }
    // Optional ordered lookahead. A decline has no side effects. Success
    // creates the context and restores KV, deferring cache accounting until
    // the original scheduler position (possibly after batched COW).
    virtual std::optional<std::size_t> try_stage_prefix(const RequestId&,
                                                        const std::vector<TokenId>&,
                                                        const std::vector<BatchInput>&) {
        return std::nullopt;
    }
    virtual void finish_staged_prefix(const RequestId&, const std::vector<TokenId>&) {
        throw std::logic_error("no staged prefix");
    }
    // Publish pages, including a partial tail, of committed input history only; sampled output has
    // no KV yet.
    virtual void cache_prefix(const RequestId&) {}
    virtual void clear_prefix_cache() {}
    virtual std::vector<float> append(const RequestId&, const std::vector<TokenId>&) = 0;
    // Optional acceleration of the already scheduled decode prefix. A result
    // commits all rows, in input order. Nullopt leaves committed histories intact;
    // preflight capacity rejection does not evict, but rollback after preparation
    // retains applied LRU pressure evictions (as ordinary append does). Never
    // publishes prefixes or samples tokens. Unsupported runners fall back.
    virtual std::optional<std::vector<std::vector<float>>>
    append_decode_batch(const std::vector<DecodeInput>&) {
        return std::nullopt;
    }
    virtual DecodeBatchStats decode_batch_stats() const {
        return {};
    }
    // Select only a consecutive prefix; Engine validates size and executes the remainder in order.
    virtual std::size_t batch_prefix_size(const std::vector<BatchInput>& inputs) {
        return inputs.size();
    }
    virtual void set_batch_policy(BatchPolicy) {}
    virtual BatchSpaceStats batch_space_stats() const {
        return {};
    }
    virtual bool supports_packed_prefill() const {
        return false;
    }
    virtual PrefillBatchStats prefill_batch_stats() const {
        return {};
    }
    // One final logit vector per chunk, in scheduler order. Same transaction
    // and fallback contract as append_decode_batch.
    virtual std::optional<std::vector<std::vector<float>>>
    append_batch(const std::vector<BatchInput>& chunks) {
        std::vector<DecodeInput> decode;
        for (const auto& chunk : chunks) {
            if (!chunk.decode || chunk.tokens.size() != 1)
                return std::nullopt;
            decode.push_back({chunk.id, chunk.tokens.front()});
        }
        return append_decode_batch(decode);
    }
    virtual GenerationResult append_generation(const RequestId& id,
                                               const std::vector<TokenId>& tokens) {
        return append(id, tokens);
    }
    // Sampling requires logits. Greedy generation can return only the selected ID.
    virtual GenerationResult append_scheduled(const RequestId& id,
                                              const std::vector<TokenId>& tokens,
                                              SchedulePhase,
                                              bool require_logits = false) {
        if (require_logits)
            return append(id, tokens);
        return append_generation(id, tokens);
    }
    virtual std::optional<std::vector<GenerationResult>>
    append_generation_batch(const std::vector<BatchInput>&, bool require_logits = false);
    virtual void release(const RequestId&) = 0;
    virtual void clear() = 0;
    virtual RunnerStats stats() const = 0;
    virtual KvCapacityLedger capacity_ledger() const {
        return {};
    }
    virtual std::size_t sampled_id_downloaded_bytes() const {
        return 0;
    }
    virtual ExecutionStats execution_stats() const {
        return {};
    }
    virtual void set_execution_timing(bool) {}
    virtual CostStats cost_stats() const {
        return {};
    }
    virtual void set_cost_timing(bool) {}
};
std::unique_ptr<ModelRunner> make_cpu_runner(std::shared_ptr<ModelWeights>,
                                             int context,
                                             KvCacheConfig kv = {},
                                             std::shared_ptr<tinyinfer::cpu::ThreadPool> pool = {});
#ifdef MINIPREFIX_ENABLE_CUDA
// Both mixed modes store paged K/V in FP16 and return FP32 logits.
enum class CudaPrecision { FP32, FP16, BF16 };
enum class CudaDecodeMode { Eager, Graph };
std::unique_ptr<ModelRunner> load_cuda_runner(const std::string& path,
                                              int context,
                                              KvCacheConfig kv = {},
                                              CudaPrecision precision = CudaPrecision::FP32,
                                              CudaDecodeMode decode = CudaDecodeMode::Eager);
std::unique_ptr<ModelRunner> make_cuda_runner(std::shared_ptr<ModelWeights>,
                                              int context,
                                              KvCacheConfig kv = {},
                                              CudaPrecision precision = CudaPrecision::FP32,
                                              CudaDecodeMode decode = CudaDecodeMode::Eager);
#endif
} // namespace miniprefix
