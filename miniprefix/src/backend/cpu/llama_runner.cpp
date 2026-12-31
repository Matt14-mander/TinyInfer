#include "miniprefix/model.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/backend/cpu/thread_pool.h"
#include "tinyinfer/ops/basic_ops.h"
#include <algorithm>
#include <cmath>

namespace miniprefix {
namespace {
using tinyinfer::Tensor;
Tensor rms(const Tensor& x, const Tensor& weight, float eps) {
    Tensor out(x.shape());
    const auto width = x.shape()[1];
    for (std::int64_t r = 0; r < x.shape()[0]; ++r) {
        float sum = 0;
        for (int d = 0; d < width; ++d) {
            float v = x.at(r * width + d);
            sum += v * v;
        }
        const float scale = 1 / std::sqrt(sum / float(width) + eps);
        for (int d = 0; d < width; ++d)
            out.at(r * width + d) = x.at(r * width + d) * scale * weight.at(d);
    }
    return out;
}
void rope(Tensor& x, int heads, int dim, int start, float theta) {
    for (int row = 0; row < x.shape()[0]; ++row)
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < dim / 2; ++d) {
                const float angle = float(start + row) / std::pow(theta, float(2 * d) / float(dim));
                const float cs = std::cos(angle), sn = std::sin(angle);
                const auto i = (row * heads + h) * dim + d, j = i + dim / 2;
                const float a = x.at(i), b = x.at(j);
                x.at(i) = a * cs - b * sn;
                x.at(j) = b * cs + a * sn;
            }
}
class CpuRunner final : public ModelRunner {
    std::shared_ptr<ModelWeights> weights_;
    std::shared_ptr<tinyinfer::cpu::ThreadPool> pool_;
    KVManager kv_;
    CostStats costs_;
    bool cost_timing_ = false;
    std::vector<float> keys_, values_;
    std::map<std::string, std::unique_ptr<tinyinfer::cpu::PackedMatMulRhs>> packed_;

    Tensor linear(const Tensor& x, const std::string& name) {
        auto& packed = packed_[name];
        if (!packed) {
            if (name == "lm_head.weight" && config().tied)
                packed = std::make_unique<tinyinfer::cpu::PackedMatMulRhs>(
                    weights_->get("model.embed_tokens.weight"), true);
            else
                packed = std::make_unique<tinyinfer::cpu::PackedMatMulRhs>(weights_->get(name));
        }
        Tensor result({x.shape()[0], static_cast<std::int64_t>(packed->columns())});
        tinyinfer::cpu::matmul_packed_simd(x, *packed, result, {}, pool_.get());
        return result;
    }

public:
    CpuRunner(std::shared_ptr<ModelWeights> w,
              int context,
              KvCacheConfig kv,
              std::shared_ptr<tinyinfer::cpu::ThreadPool> pool)
        : weights_(std::move(w)), pool_(std::move(pool)),
          kv_(kv, config().layers, config().kv_width(), context, config().vocabulary) {
        if (context < 1 || context > config().context)
            throw std::invalid_argument("invalid runner context");
        keys_.resize(kv_.reserved_bytes() / sizeof(float) / 2);
        values_.resize(keys_.size());
    }
    const ModelConfig& config() const override {
        return weights_->config;
    }
    CostStats cost_stats() const override {
        auto result = kv_.cost_stats();
        result.cow_pages = costs_.cow_pages;
        result.cow_bytes = costs_.cow_bytes;
        result.cow_copy_ns = costs_.cow_copy_ns;
        result.cow_timed_copies = costs_.cow_timed_copies;
        return result;
    }
    void set_cost_timing(bool enabled) override {
        cost_timing_ = enabled;
        kv_.set_cost_timing(enabled);
    }
    std::size_t batch_prefix_size(const std::vector<BatchInput>& inputs) override {
        return kv_.batch_prefix_size(inputs);
    }
    void set_batch_policy(BatchPolicy policy) override {
        kv_.set_batch_policy(policy);
    }
    BatchSpaceStats batch_space_stats() const override {
        return kv_.batch_space_stats();
    }
    KvCapacityLedger capacity_ledger() const override {
        return kv_.capacity_ledger();
    }
    int context_limit() const override {
        return kv_.context_limit();
    }
    KvAdmission reserve_request(const RequestId& id, std::size_t tokens) override {
        return kv_.reserve_request(id, tokens);
    }
    KvAdmission reserve_request(const RequestId& id,
                                std::size_t tokens,
                                const std::vector<TokenId>& prompt) override {
        return kv_.reserve_request(id, tokens, prompt);
    }
    void release_reservation(const RequestId& id) noexcept override {
        kv_.release_reservation(id);
    }
    void create(const RequestId& id) override {
        kv_.create(id);
    }
    void fork_sequence(const RequestId& source, const RequestId& target) override {
        kv_.fork_sequence(source, target);
    }
    std::size_t reuse_prefix(const RequestId& id, const std::vector<TokenId>& prompt) override {
        return kv_.reuse_prefix(id, prompt);
    }
    void cache_prefix(const RequestId& id) override {
        kv_.cache_prefix(id);
    }
    void clear_prefix_cache() override {
        kv_.clear_prefix_cache();
    }
    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& tokens) override {
        tinyinfer::cpu::ThreadPool::CallerBinding caller(pool_.get());
        auto append = kv_.prepare_append(id, tokens);
        const auto& s = append.sequence();
        if (append.tail_copy())
            ++costs_.cow_pages;
        {
            CostTimer timer(cost_timing_ && bool(append.tail_copy()), costs_.cow_copy_ns);
            append.copy_shared_tail(
                [&](std::size_t destination, std::size_t source, std::size_t count) {
                    std::copy_n(keys_.data() + source, count, keys_.data() + destination);
                    std::copy_n(values_.data() + source, count, values_.data() + destination);
                    costs_.cow_bytes += 2 * count * sizeof(float);
                });
        }
        if (cost_timing_ && append.tail_copy())
            ++costs_.cow_timed_copies;
        const auto& c = config();
        const int n = static_cast<int>(tokens.size()), dim = c.head_dimension(), kv = c.kv_width();
        Tensor x({n, c.hidden});
        const auto& embedding = weights_->get("model.embed_tokens.weight");
        for (int row = 0; row < n; ++row) {
            std::copy_n(embedding.data<float>() + std::size_t(tokens[row]) * c.hidden,
                        c.hidden,
                        x.data<float>() + row * c.hidden);
        }
        // Resolve layer/token offsets once; resource ownership stays in KVManager.
        std::vector<std::size_t> offsets(s.used + n);
        for (int l = 0; l < c.layers; ++l) {
            auto p = "model.layers." + std::to_string(l) + ".";
            for (int t = 0; t < s.used + n; ++t)
                offsets[t] = kv_.offset(s, l, t);
            auto normalized = rms(x, weights_->get(p + "input_layernorm.weight"), c.rms_epsilon);
            auto q = linear(normalized, p + "self_attn.q_proj.weight"),
                 k = linear(normalized, p + "self_attn.k_proj.weight"),
                 v = linear(normalized, p + "self_attn.v_proj.weight");
            if (c.qkv_bias) {
                tinyinfer::ops::add_out(q, q, weights_->get(p + "self_attn.q_proj.bias"));
                tinyinfer::ops::add_out(k, k, weights_->get(p + "self_attn.k_proj.bias"));
                tinyinfer::ops::add_out(v, v, weights_->get(p + "self_attn.v_proj.bias"));
            }
            rope(q, c.heads, dim, s.used, c.rope_theta);
            rope(k, c.kv_heads, dim, s.used, c.rope_theta);
            for (int row = 0; row < n; ++row) {
                const auto offset = offsets[s.used + row];
                std::copy_n(k.data<float>() + row * kv, kv, keys_.data() + offset);
                std::copy_n(v.data<float>() + row * kv, kv, values_.data() + offset);
            }
            Tensor contexts({n, c.hidden});
            for (int row = 0; row < n; ++row)
                for (int h = 0; h < c.heads; ++h) {
                    const int length = s.used + row + 1, kh = h / (c.heads / c.kv_heads);
                    std::vector<float> scores(length);
                    float maximum = -INFINITY;
                    for (int t = 0; t < length; ++t) {
                        const auto offset = offsets[t] + kh * dim;
                        float score = 0;
                        for (int d = 0; d < dim; ++d)
                            score += q.at((row * c.heads + h) * dim + d) * keys_[offset + d];
                        scores[t] = score / std::sqrt(float(dim));
                        maximum = std::max(maximum, scores[t]);
                    }
                    float denominator = 0;
                    for (auto& score : scores) {
                        score = std::exp(score - maximum);
                        denominator += score;
                    }
                    for (int d = 0; d < dim; ++d) {
                        float total = 0;
                        for (int t = 0; t < length; ++t)
                            total += (scores[t] / denominator) * values_[offsets[t] + kh * dim + d];
                        contexts.at((row * c.heads + h) * dim + d) = total;
                    }
                }
            x = tinyinfer::ops::add(x, linear(contexts, p + "self_attn.o_proj.weight"));
            normalized =
                rms(x, weights_->get(p + "post_attention_layernorm.weight"), c.rms_epsilon);
            auto gate = linear(normalized, p + "mlp.gate_proj.weight"),
                 up = linear(normalized, p + "mlp.up_proj.weight");
            for (std::size_t i = 0; i < gate.numel(); ++i) {
                const float a = gate.at(i);
                gate.at(i) = (a / (1 + std::exp(-a))) * up.at(i);
            }
            x = tinyinfer::ops::add(x, linear(gate, p + "mlp.down_proj.weight"));
        }
        auto normalized =
            rms(x.narrow(0, n - 1, 1), weights_->get("model.norm.weight"), c.rms_epsilon);
        auto logits = linear(normalized, "lm_head.weight");
        std::vector<float> result(logits.data<float>(), logits.data<float>() + c.vocabulary);
        for (float v : result)
            if (!std::isfinite(v))
                throw std::runtime_error("nonfinite logits");
        append.commit();
        return result;
    }
    void release(const RequestId& id) override {
        kv_.release(id);
    }
    void clear() override {
        kv_.clear();
    }
    RunnerStats stats() const override {
        // KVManager counts forward_tokens once, when append.commit() succeeds.
        RunnerStats result{};
        result.update_kv_stats(kv_.stats());
        return result;
    }
};
} // namespace
std::unique_ptr<ModelRunner> make_cpu_runner(std::shared_ptr<ModelWeights> weights,
                                             int context,
                                             KvCacheConfig kv,
                                             std::shared_ptr<tinyinfer::cpu::ThreadPool> pool) {
    return std::make_unique<CpuRunner>(std::move(weights), context, kv, std::move(pool));
}
} // namespace miniprefix
