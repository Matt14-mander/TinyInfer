#include "miniprefix/quantized_cpu_runner.h"

#include "paged_decoder_kv.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>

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

    std::vector<float> forward(const RequestId& id, const std::vector<TokenId>& tokens,
                               std::optional<cpu::AppendMode> mode) {
        auto it = contexts_.find(id);
        if (it == contexts_.end() || !it->second) throw std::invalid_argument("unknown sequence");
        auto& ctx = *it->second;
        // Allocate the returned buffer before committing KV. Copying the
        // validated FP32 row and moving the vector cannot fail after commit.
        std::vector<float> result(config().vocabulary);
        auto row = mode ? ctx.append(tokens, *mode) : ctx.append(tokens);
        std::memcpy(result.data(), row.data(), result.size()*sizeof(float));
        stats_.forward_tokens += tokens.size();
        return result;
    }

public:
    QuantizedCpuRunner(cpu::MpfxDecoder model, std::shared_ptr<const cpu::ProjectionScheduler> scheduler, DenseKvConfig dense,
                       std::optional<KvCacheConfig> pages = std::nullopt)
        : model_(std::move(model)), scheduler_(std::move(scheduler)), dense_(std::move(dense)),
          bytes_per_context_(model_.plan.dense_kv_bytes()) {
        config().validate();
        if (!dense_.allocator) throw std::invalid_argument("missing context allocator");
        if (!scheduler_ || !model_.plan.preinterleaved())
            throw std::invalid_argument("quantized CPU runner requires a prepared A8 plan and scheduler");
        if (model_.plan.context_limit() > config().context ||
            model_.plan.vocabulary_size() != config().vocabulary)
            throw std::invalid_argument("decoder plan disagrees with model metadata");
        if (pages) pages_ = std::make_unique<PagedDecoderPool>(
            *pages, model_.plan.kv_layout(), config().vocabulary, dense_.allocator);
    }

    const ModelConfig& config() const override { return model_.config; }
    int context_limit() const override { return static_cast<int>(model_.plan.context_limit()); }

    KvAdmission reserve_request(const RequestId& id, std::size_t tokens) override {
        return reserve(id, tokens, nullptr);
    }
    KvAdmission reserve_request(const RequestId& id, std::size_t tokens,
                                const std::vector<TokenId>& prompt) override {
        return reserve(id, tokens, &prompt);
    }

private:
    KvAdmission reserve(const RequestId& id, std::size_t tokens, const std::vector<TokenId>* prompt) {
        if (id.empty() || contexts_.count(id) || !tokens || tokens > std::size_t(context_limit()))
            throw std::invalid_argument("invalid or duplicate KV reservation");
        if (pages_) {
            auto& manager = pages_->manager;
            auto result = prompt && manager.config().prefix_cache_blocks
                ? manager.reserve_request(id, tokens, *prompt)
                : manager.reserve_request(id, tokens);
            if (result == KvAdmission::Ready) {
                try { contexts_.emplace(id, nullptr); }
                catch (...) { pages_->manager.release_reservation(id); throw; }
            }
            return result;
        }
        if (bytes_per_context_ > dense_.budget_bytes) return KvAdmission::Impossible;
        if (contexts_.size() >= dense_.budget_bytes / bytes_per_context_) return KvAdmission::Wait;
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
        if (!pages_ || !pages_->manager.config().prefix_cache_blocks) return 0;
        auto& ctx = empty_target(id);
        pages_->manager.reuse_prefix(id, prompt);
        return ctx.restore_prefix();
    }
    void fork_sequence(const RequestId& source, const RequestId& target) override {
        if (!pages_) throw std::logic_error("fork unsupported");
        auto& ctx = empty_target(target);
        pages_->manager.fork_sequence(source, target);
        ctx.restore_prefix();
    }
    void cache_prefix(const RequestId& id) override {
        if (pages_ && pages_->manager.config().prefix_cache_blocks) pages_->manager.cache_prefix(id);
    }
    void clear_prefix_cache() override {
        if (pages_) pages_->manager.clear_prefix_cache();
    }
    CostStats cost_stats() const override { return pages_ ? pages_->cost_stats() : CostStats{}; }
    void set_cost_timing(bool enabled) override { if (pages_) pages_->set_cost_timing(enabled); }
    KvCapacityLedger capacity_ledger() const override {
        return pages_ ? pages_->manager.capacity_ledger() : KvCapacityLedger{};
    }

    void release_reservation(const RequestId& id) noexcept override {
        auto it = contexts_.find(id);
        if (it != contexts_.end() && !it->second) {
            if (pages_) pages_->manager.release_reservation(id);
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
        if (it->second) throw std::invalid_argument("duplicate sequence");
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
        if (pages_) return;
        ++stats_.live_sequences;
        stats_.live_kv_bytes += bytes_per_context_;
        stats_.peak_kv_bytes = std::max(stats_.peak_kv_bytes, stats_.live_kv_bytes);
    }

    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& tokens) override {
        return forward(id, tokens, std::nullopt);
    }

    GenerationResult append_scheduled(const RequestId& id, const std::vector<TokenId>& tokens,
                                      SchedulePhase phase) override {
        switch (phase) {
        case SchedulePhase::Prefill: return forward(id, tokens, cpu::AppendMode::Prefill);
        case SchedulePhase::Decode: return forward(id, tokens, cpu::AppendMode::Decode);
        }
        throw std::invalid_argument("unknown execution phase");
    }

    void release(const RequestId& id) override {
        auto it = contexts_.find(id);
        if (it == contexts_.end() || !it->second) throw std::invalid_argument("unknown sequence");
        contexts_.erase(it);
        if (pages_) return;
        --stats_.live_sequences;
        stats_.live_kv_bytes -= bytes_per_context_;
    }

    void clear() override {
        contexts_.clear();
        if (pages_) pages_->manager.clear();
        stats_.live_sequences = stats_.live_kv_bytes = 0;
    }

    RunnerStats stats() const override {
        auto result = stats_;
        if (pages_) result.update_kv_stats(pages_->manager.stats());
        else result.kv_reserved_bytes = contexts_.size() * bytes_per_context_;
        return result;
    }
};
} // namespace

std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler, DenseKvConfig dense) {
    return std::make_unique<QuantizedCpuRunner>(std::move(model), std::move(scheduler), std::move(dense));
}
std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler) {
    return make_quantized_cpu_runner(std::move(model), std::move(scheduler), {});
}
std::unique_ptr<ModelRunner> make_paged_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler, KvCacheConfig pages,
    std::shared_ptr<tinyinfer::Allocator> allocator) {
    return std::make_unique<QuantizedCpuRunner>(std::move(model), std::move(scheduler),
                                                DenseKvConfig{SIZE_MAX, std::move(allocator)}, pages);
}
} // namespace miniprefix
