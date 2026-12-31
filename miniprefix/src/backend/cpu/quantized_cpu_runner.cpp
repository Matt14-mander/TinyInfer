#include "miniprefix/quantized_cpu_runner.h"

#include "paged_decoder_kv.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace miniprefix {
namespace {
namespace cpu = tinyinfer::cpu;

class QuantizedCpuRunner final : public ModelRunner {
    cpu::MpfxDecoder model_;
    std::shared_ptr<const cpu::ProjectionScheduler> scheduler_;
    DenseKvConfig dense_;
    std::unique_ptr<PagedDecoderPool> pages_; // Outlives contexts_.
    // One entry per slot. Null until the request first executes.
    std::map<RequestId, std::unique_ptr<cpu::DecodeContext>> contexts_;
    std::size_t bytes_per_context_;
    RunnerStats stats_;
    DecodeBatchStats batches_;
    PrefillBatchStats prefill_;
    std::optional<cpu::DecodeBatchWorkspace> workspace_;
    std::shared_ptr<cpu::DecodeBatchProfile> profile_;
    std::shared_ptr<cpu::DecodeProfile> single_;
    const cpu::PrefillPolicy policy_;

    std::vector<float> forward(const RequestId& id,
                               const std::vector<TokenId>& tokens,
                               std::optional<cpu::AppendMode> mode) {
        auto it = contexts_.find(id);
        if (it == contexts_.end() || !it->second)
            throw std::invalid_argument("unknown sequence");
        auto& ctx = *it->second;
        // Allocate the returned buffer before committing KV. Copying the
        // validated FP32 row and moving the vector cannot fail after commit.
        std::vector<float> result(config().vocabulary);
        auto row =
            mode ? ctx.append(tokens, *mode, single_.get()) : ctx.append(tokens, single_.get());
        std::memcpy(result.data(), row.data(), result.size() * sizeof(float));
        stats_.forward_tokens += tokens.size();
        return result;
    }

public:
    QuantizedCpuRunner(cpu::MpfxDecoder model,
                       std::shared_ptr<const cpu::ProjectionScheduler> scheduler,
                       DenseKvConfig dense,
                       std::optional<KvCacheConfig> pages,
                       std::shared_ptr<cpu::DecodeBatchProfile> profile,
                       std::shared_ptr<cpu::DecodeProfile> single,
                       cpu::PrefillPolicy policy)
        : model_(std::move(model)), scheduler_(std::move(scheduler)), dense_(std::move(dense)),
          bytes_per_context_(model_.plan.dense_kv_bytes()), profile_(std::move(profile)),
          single_(std::move(single)), policy_(policy) {
        config().validate();
        if (!dense_.allocator)
            throw std::invalid_argument("missing context allocator");
        if (!scheduler_ || !model_.plan.preinterleaved())
            throw std::invalid_argument(
                "quantized CPU runner requires a prepared A8 plan and scheduler");
        if (model_.plan.context_limit() > config().context ||
            model_.plan.vocabulary_size() != config().vocabulary)
            throw std::invalid_argument("decoder plan disagrees with model metadata");
        if (pages)
            pages_ = std::make_unique<PagedDecoderPool>(
                *pages, model_.plan.kv_layout(), config().vocabulary, dense_.allocator);
    }

    const ModelConfig& config() const override {
        return model_.config;
    }
    int context_limit() const override {
        return static_cast<int>(model_.plan.context_limit());
    }

    KvAdmission reserve_request(const RequestId& id, std::size_t tokens) override {
        return reserve(id, tokens, nullptr);
    }
    KvAdmission reserve_request(const RequestId& id,
                                std::size_t tokens,
                                const std::vector<TokenId>& prompt) override {
        return reserve(id, tokens, &prompt);
    }

private:
    KvAdmission
    reserve(const RequestId& id, std::size_t tokens, const std::vector<TokenId>* prompt) {
        if (id.empty() || contexts_.count(id) || !tokens || tokens > std::size_t(context_limit()))
            throw std::invalid_argument("invalid or duplicate KV reservation");
        if (pages_) {
            auto& manager = pages_->manager;
            auto result = prompt && manager.config().prefix_cache_blocks
                              ? manager.reserve_request(id, tokens, *prompt)
                              : manager.reserve_request(id, tokens);
            if (result == KvAdmission::Ready) {
                try {
                    contexts_.emplace(id, nullptr);
                } catch (...) {
                    pages_->manager.release_reservation(id);
                    throw;
                }
            }
            return result;
        }
        if (bytes_per_context_ > dense_.budget_bytes)
            return KvAdmission::Impossible;
        if (contexts_.size() >= dense_.budget_bytes / bytes_per_context_)
            return KvAdmission::Wait;
        contexts_.emplace(id, nullptr);
        return KvAdmission::Ready;
    }

    cpu::DecodeContext& empty_target(const RequestId& id) {
        auto it = contexts_.find(id);
        if (it == contexts_.end() || !it->second || it->second->length())
            throw std::invalid_argument("expected an empty live decoder");
        return *it->second;
    }

public:
    std::size_t reuse_prefix(const RequestId& id, const std::vector<TokenId>& prompt) override {
        if (!pages_ || !pages_->manager.config().prefix_cache_blocks)
            return 0;
        auto& ctx = empty_target(id);
        pages_->manager.reuse_prefix(id, prompt);
        return ctx.restore_prefix();
    }
    std::optional<std::size_t> try_stage_prefix(const RequestId& id,
                                                const std::vector<TokenId>& prompt,
                                                const std::vector<BatchInput>& prior) override {
        if (!pages_ || !pages_->manager.can_stage_prefix(id, prompt, prior))
            return std::nullopt;
        create(id);
        try {
            pages_->manager.stage_prefix(id, prompt);
            return empty_target(id).restore_prefix();
        } catch (...) {
            release(id);
            throw;
        }
    }
    void finish_staged_prefix(const RequestId& id, const std::vector<TokenId>& prompt) override {
        pages_->manager.finish_staged_prefix(id, prompt);
    }
    void fork_sequence(const RequestId& source, const RequestId& target) override {
        if (!pages_)
            throw std::logic_error("fork unsupported");
        auto& ctx = empty_target(target);
        pages_->manager.fork_sequence(source, target);
        ctx.restore_prefix();
    }
    void cache_prefix(const RequestId& id) override {
        if (pages_ && pages_->manager.config().prefix_cache_blocks)
            pages_->manager.cache_prefix(id);
    }
    void clear_prefix_cache() override {
        if (pages_)
            pages_->manager.clear_prefix_cache();
    }
    CostStats cost_stats() const override {
        return pages_ ? pages_->cost_stats() : CostStats{};
    }
    void set_cost_timing(bool enabled) override {
        if (pages_)
            pages_->set_cost_timing(enabled);
    }
    KvCapacityLedger capacity_ledger() const override {
        return pages_ ? pages_->manager.capacity_ledger() : KvCapacityLedger{};
    }

    void release_reservation(const RequestId& id) noexcept override {
        auto it = contexts_.find(id);
        if (it != contexts_.end() && !it->second) {
            if (pages_)
                pages_->manager.release_reservation(id);
            contexts_.erase(it);
        }
    }

    void create(const RequestId& id) override {
        auto it = contexts_.find(id);
        if (it == contexts_.end()) {
            // Direct diagnostic requests must compete for the same slots.
            if (reserve_request(id, context_limit()) != KvAdmission::Ready)
                throw KvCapacityError("KV budget exhausted");
            it = contexts_.find(id);
        }
        if (it->second)
            throw std::invalid_argument("duplicate sequence");
        try {
            std::unique_ptr<cpu::DecodeContext> ctx;
            if (pages_) {
                ctx.reset(new cpu::DecodeContext(
                    model_.plan.create_context_with_kv(pages_->create(id), dense_.allocator)));
            } else {
                ctx.reset(new cpu::DecodeContext(model_.plan.create_context(dense_.allocator)));
            }
            ctx->set_thread_pool(scheduler_->pool());
            ctx->enable_joint_decode();
            ctx->set_projection_scheduler(scheduler_);
            it->second = std::move(ctx);
        } catch (const std::bad_alloc&) {
            release_reservation(id);
            throw KvCapacityError("context allocation failed");
        } catch (...) {
            release_reservation(id);
            throw;
        }
        if (pages_)
            return;
        ++stats_.live_sequences;
        stats_.live_kv_bytes += bytes_per_context_;
        stats_.peak_kv_bytes = std::max(stats_.peak_kv_bytes, stats_.live_kv_bytes);
    }

    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& tokens) override {
        return forward(id, tokens, std::nullopt);
    }

    GenerationResult append_scheduled(const RequestId& id,
                                      const std::vector<TokenId>& tokens,
                                      SchedulePhase phase,
                                      bool) override {
        switch (phase) {
        case SchedulePhase::Prefill:
            return forward(id, tokens, cpu::AppendMode::Prefill);
        case SchedulePhase::Decode:
            return forward(id, tokens, cpu::AppendMode::Decode);
        }
        throw std::invalid_argument("unknown execution phase");
    }

    DecodeBatchStats decode_batch_stats() const override {
        return batches_;
    }
    BatchSpaceStats batch_space_stats() const override {
        return pages_ ? pages_->manager.batch_space_stats() : BatchSpaceStats{};
    }
    void set_batch_policy(BatchPolicy policy) override {
        if (pages_)
            pages_->manager.set_batch_policy(policy);
    }
    std::size_t batch_prefix_size(const std::vector<BatchInput>& inputs) override {
        return pages_ ? pages_->manager.batch_prefix_size(inputs) : inputs.size();
    }

    std::optional<std::vector<std::vector<float>>>
    append_decode_batch(const std::vector<DecodeInput>& inputs) override {
        if (inputs.size() < 2)
            return std::nullopt;
        std::vector<cpu::DecodeBatchRow> rows;
        rows.reserve(inputs.size());
        std::unordered_set<cpu::DecodeContext*> seen;
        for (const auto& item : inputs) {
            auto it = contexts_.find(item.id);
            auto* ctx = it == contexts_.end() ? nullptr : it->second.get();
            if (!ctx || !ctx->length() || ctx->length() >= std::size_t(context_limit()) ||
                item.token < 0 || item.token >= config().vocabulary || !seen.insert(ctx).second) {
                ++batches_.fallbacks;
                return std::nullopt;
            }
            rows.push_back({ctx, item.token});
        }
        auto result = execute_batch(
            inputs.size(),
            rows.size(),
            batches_.fallbacks,
            [&] { return pages_->manager.prepare_decode_batch(inputs); },
            [&] { return workspace_->decode(rows, profile_.get()); });
        if (!result)
            return std::nullopt;
        ++batches_.batches;
        batches_.rows += rows.size();
        return result;
    }

    bool supports_packed_prefill() const override {
        const auto options = model_.plan.int8_options();
        return options && !options->fp32_head;
    }
    PrefillBatchStats prefill_batch_stats() const override {
        return prefill_;
    }

    std::optional<std::vector<std::vector<float>>>
    append_batch(const std::vector<BatchInput>& inputs) override {
        if (inputs.size() < 2)
            return std::nullopt;
        const auto decodes = static_cast<std::size_t>(std::count_if(
            inputs.begin(), inputs.end(), [](const BatchInput& input) { return input.decode; }));
        if (decodes == inputs.size() || !supports_packed_prefill())
            return ModelRunner::append_batch(inputs);

        std::vector<cpu::PrefillBatchChunk> chunks;
        chunks.reserve(inputs.size());
        std::unordered_set<cpu::DecodeContext*> seen;
        std::size_t tokens = 0;
        for (const auto& item : inputs) {
            auto it = contexts_.find(item.id);
            auto* ctx = it == contexts_.end() ? nullptr : it->second.get();
            if (!ctx || !seen.insert(ctx).second || item.tokens.empty() ||
                (item.decode && (item.tokens.size() != 1 || !ctx->length())) ||
                item.tokens.size() > std::size_t(context_limit()) - ctx->length() ||
                std::any_of(item.tokens.begin(), item.tokens.end(), [&](TokenId token) {
                    return token < 0 || token >= config().vocabulary;
                })) {
                ++prefill_.fallbacks;
                return std::nullopt;
            }
            chunks.push_back({ctx, item.tokens.data(), item.tokens.size()});
            tokens += item.tokens.size();
        }
        auto result = execute_batch(
            inputs.size(),
            tokens,
            prefill_.fallbacks,
            [&] { return pages_->manager.prepare_batch(inputs); },
            [&] {
                return workspace_->prefill(chunks,
                                           profile_.get(),
                                           policy_.parallel_attention,
                                           policy_.optimize_operators,
                                           policy_.ffn_tile,
                                           policy_.dispatch);
            });
        if (!result)
            return std::nullopt;
        if (decodes)
            ++prefill_.mixed_batches;
        else
            ++prefill_.prefill_batches;
        prefill_.prefill_tokens += tokens - decodes;
        prefill_.decode_tokens += decodes;
        return result;
    }

private:
    template <class Prepare, class Compute>
    std::optional<std::vector<std::vector<float>>> execute_batch(std::size_t requests,
                                                                 std::size_t tokens,
                                                                 std::size_t& fallbacks,
                                                                 Prepare prepare,
                                                                 Compute compute) {
        // Reserve independent caller-owned results before any KV publication.
        const auto vocab = std::size_t(config().vocabulary);
        std::vector<std::vector<float>> result(requests);
        for (auto& row : result)
            row.resize(vocab);
        if (pages_) {
            auto& pending = pages_->prepared;
            pending = prepare();
            if (pending.empty()) {
                ++fallbacks;
                return std::nullopt;
            }
            std::reverse(pending.begin(), pending.end());
        }
        const float* logits;
        try {
            if (!workspace_)
                workspace_.emplace();
            logits = compute();
        } catch (...) {
            // The workspace rolled back claimed rows. Release any later rows
            // still held by the manager's batch preparation.
            if (pages_)
                pages_->prepared.clear();
            throw;
        }
        for (std::size_t i = 0; i < requests; ++i)
            std::memcpy(result[i].data(), logits + i * vocab, vocab * sizeof(float));
        if (!pages_)
            stats_.forward_tokens += tokens;
        return result;
    }

public:
    void release(const RequestId& id) override {
        auto it = contexts_.find(id);
        if (it == contexts_.end() || !it->second)
            throw std::invalid_argument("unknown sequence");
        contexts_.erase(it);
        if (pages_)
            return;
        --stats_.live_sequences;
        stats_.live_kv_bytes -= bytes_per_context_;
    }

    void clear() override {
        contexts_.clear();
        workspace_.reset();
        if (pages_)
            pages_->manager.clear();
        stats_.live_sequences = stats_.live_kv_bytes = 0;
    }

    RunnerStats stats() const override {
        auto result = stats_;
        if (pages_)
            result.update_kv_stats(pages_->manager.stats());
        else
            result.kv_reserved_bytes = contexts_.size() * bytes_per_context_;
        return result;
    }
};
} // namespace

std::unique_ptr<ModelRunner>
make_quantized_cpu_runner(tinyinfer::cpu::MpfxDecoder model,
                          std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler,
                          DenseKvConfig dense,
                          std::shared_ptr<cpu::DecodeBatchProfile> profile,
                          std::shared_ptr<cpu::DecodeProfile> single,
                          bool parallel_prefill,
                          bool optimize_prefill,
                          cpu::PrefillDispatch dispatch) {
    return std::make_unique<QuantizedCpuRunner>(
        std::move(model),
        std::move(scheduler),
        std::move(dense),
        std::nullopt,
        std::move(profile),
        std::move(single),
        cpu::PrefillPolicy{
            parallel_prefill, optimize_prefill, cpu::default_prefill_policy.ffn_tile, dispatch});
}
std::unique_ptr<ModelRunner>
make_quantized_cpu_runner(tinyinfer::cpu::MpfxDecoder model,
                          std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler) {
    return make_quantized_cpu_runner(std::move(model), std::move(scheduler), {});
}
std::unique_ptr<ModelRunner> make_paged_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler,
    KvCacheConfig pages,
    std::shared_ptr<tinyinfer::Allocator> allocator,
    std::shared_ptr<cpu::DecodeBatchProfile> profile,
    std::shared_ptr<cpu::DecodeProfile> single,
    bool parallel_prefill,
    bool optimize_prefill,
    cpu::W8A8Tile ffn_tile,
    cpu::PrefillDispatch dispatch) {
    return std::make_unique<QuantizedCpuRunner>(
        std::move(model),
        std::move(scheduler),
        DenseKvConfig{SIZE_MAX, std::move(allocator)},
        pages,
        std::move(profile),
        std::move(single),
        cpu::PrefillPolicy{parallel_prefill, optimize_prefill, ffn_tile, dispatch});
}
} // namespace miniprefix
