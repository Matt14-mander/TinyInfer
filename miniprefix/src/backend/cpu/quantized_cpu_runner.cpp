#include "miniprefix/quantized_cpu_runner.h"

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
    std::map<RequestId, std::unique_ptr<cpu::DecodeContext>> contexts_;
    std::size_t bytes_per_context_;
    RunnerStats stats_;

    std::vector<float> forward(const RequestId& id, const std::vector<TokenId>& tokens,
                               std::optional<cpu::AppendMode> mode) {
        auto it = contexts_.find(id);
        if (it == contexts_.end()) throw std::invalid_argument("unknown sequence");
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
    QuantizedCpuRunner(cpu::MpfxDecoder model, std::shared_ptr<const cpu::ProjectionScheduler> scheduler)
        : model_(std::move(model)), scheduler_(std::move(scheduler)),
          bytes_per_context_(model_.plan.dense_kv_bytes()) {
        config().validate();
        if (!scheduler_ || !model_.plan.preinterleaved())
            throw std::invalid_argument("quantized CPU runner requires a prepared A8 plan and scheduler");
        if (model_.plan.context_limit() > config().context ||
            model_.plan.vocabulary_size() != config().vocabulary)
            throw std::invalid_argument("decoder plan disagrees with model metadata");
    }

    const ModelConfig& config() const override { return model_.config; }
    int context_limit() const override { return static_cast<int>(model_.plan.context_limit()); }

    void create(const RequestId& id) override {
        if (id.empty() || contexts_.count(id)) throw std::invalid_argument("invalid or duplicate sequence");
        std::unique_ptr<cpu::DecodeContext> ctx(new cpu::DecodeContext(model_.plan.create_context()));
        ctx->set_thread_pool(scheduler_->pool());
        ctx->enable_joint_decode();
        ctx->set_projection_scheduler(scheduler_);
        contexts_.emplace(id, std::move(ctx));
        stats_.live_sequences = contexts_.size();
        stats_.live_kv_bytes += bytes_per_context_;
        stats_.kv_reserved_bytes = stats_.live_kv_bytes;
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
        if (!contexts_.erase(id)) throw std::invalid_argument("unknown sequence");
        stats_.live_sequences = contexts_.size();
        stats_.live_kv_bytes -= bytes_per_context_;
        stats_.kv_reserved_bytes = stats_.live_kv_bytes;
    }

    void clear() override {
        contexts_.clear();
        stats_.live_sequences = stats_.live_kv_bytes = stats_.kv_reserved_bytes = 0;
    }

    RunnerStats stats() const override { return stats_; }
};
} // namespace

std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler) {
    return std::make_unique<QuantizedCpuRunner>(std::move(model), std::move(scheduler));
}
} // namespace miniprefix
