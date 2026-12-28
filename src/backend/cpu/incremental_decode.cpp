#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "packed_checkpoint.h"
#include "int4_probe.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/ops/basic_ops.h"

#include "tinyinfer/ops/rms_norm.h"
#include "tinyinfer/ops/rope.h"
#include "tinyinfer/ops/swiglu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <limits>
#include <unordered_set>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tinyinfer::cpu {
namespace {
// Consecutive boundaries avoid two clock reads per stage. No clock reads when disabled.
class StageTimer {
    using Clock = std::chrono::steady_clock;
    DecodeProfile* profile_;
    Clock::time_point last_;
public:
    explicit StageTimer(DecodeProfile* profile) : profile_(profile) {
        if (profile_) last_ = Clock::now();
    }
    void redirect(DecodeProfile* profile) noexcept { profile_ = profile; }
    void finish(std::uint64_t DecodeProfile::* field) {
        if (!profile_) return;
        const auto now = Clock::now();
        profile_->*field += std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count();
        last_ = now;
    }
};

// Unconstrained dimensions are inferred from the first weight that defines them.
constexpr std::int64_t inferred = -1;

const Tensor& parameter(const Graph& graph, const std::string& name, const Shape& shape) {
    for (const auto& v : graph.values()) {
        if (v.name != name) continue;
        if (!graph.is_constant(v.id) || v.spec.dtype != DataType::Float32 ||
            v.spec.shape.size() != shape.size()) break;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (v.spec.shape[i] <= 0 || (shape[i] != inferred && v.spec.shape[i] != shape[i]))
                throw std::invalid_argument(std::string("incompatible decoder dimension: ") + name);
        }
        return graph.constant(v.id);
    }
    throw std::invalid_argument(std::string("missing or incompatible decoder parameter: ") + name);
}

}  // namespace

static WeightLayout layer_layout(WeightLayout base, const LayerPrecision& mask, Projection kind) {
    return mask[static_cast<std::size_t>(kind)] ? WeightLayout::Int8Panel64 : base;
}

struct DecoderLayer {
    Tensor attention_norm, ffn_norm;
    PackedMatMulRhs query, key, value, output, up, down;

    std::optional<PackedMatMulRhs> gate;

    DecoderLayer(PackedCheckpoint& reader, const mpfx::ModelConfig& c, std::size_t layer)
        : attention_norm(reader.tensor({c.hidden})), ffn_norm(reader.tensor({c.hidden})),
          query(reader.matrix(c.hidden, c.hidden, Projection::Query, layer)),
          key(reader.matrix(c.hidden, c.kv_width(), Projection::Key, layer)),
          value(reader.matrix(c.hidden, c.kv_width(), Projection::Value, layer)),
          output(reader.matrix(c.hidden, c.hidden, Projection::Output, layer)),
          up(reader.matrix(c.hidden, c.intermediate, Projection::Up, layer)),
          down(reader.matrix(c.intermediate, c.hidden, Projection::Down, layer)),
          gate(reader.matrix(c.hidden, c.intermediate, Projection::Gate, layer)) {}

    DecoderLayer(const Graph& g, const std::string& prefix, std::int64_t h,
                 std::int64_t kv_width, std::int64_t f, bool gated, WeightLayout layout,
                 std::size_t group_size, const LayerPrecision& mask)
        : attention_norm(parameter(g, prefix.empty() ? "norm_scale" : prefix + "attention_norm_scale", {h})),
          ffn_norm(parameter(g, prefix.empty() ? "norm_scale" : prefix + "ffn_norm_scale", {h})),
          query(parameter(g, prefix + "query_weight", {h, h}), false,
                layer_layout(layout, mask, Projection::Query), group_size),
          key(parameter(g, prefix + "key_weight", {h, kv_width}), false,
                layer_layout(layout, mask, Projection::Key), group_size),
          value(parameter(g, prefix + "value_weight", {h, kv_width}), false,
                layer_layout(layout, mask, Projection::Value), group_size),
          output(parameter(g, prefix + "out_weight", {h, h}), false,
                layer_layout(layout, mask, Projection::Output), group_size),
          up(parameter(g, prefix + "up_weight", {h, f}), false,
                layer_layout(layout, mask, Projection::Up), group_size),
          down(parameter(g, prefix + "down_weight", {static_cast<std::int64_t>(up.columns()), h}), false,
                layer_layout(layout, mask, Projection::Down), group_size) {
        if (gated)
            gate.emplace(parameter(g, prefix + "gate_weight", {h, static_cast<std::int64_t>(up.columns())}),
                         false, layer_layout(layout, mask, Projection::Gate), group_size);
    }
};

static WeightLayout head_layout(const std::optional<LlamaOptions>& options) {
    if (!options) return WeightLayout::RowMajor;
    if (options->int4.int8_head) return WeightLayout::Int8Panel64;
    if (options->int8.fp32_head &&
        (options->layout == WeightLayout::Int8Panel64 || options->layout == WeightLayout::Int4K4))
        return WeightLayout::Panel64;
    return options->layout;
}

struct DecoderWeights {
    std::array<std::size_t, static_cast<std::size_t>(Projection::Count)> projection_bytes() const noexcept;
    std::shared_ptr<const CheckedBlocks> segments;
    Tensor embedding, norm;
    std::optional<Tensor> position;
    std::optional<LlamaOptions> llama;
    std::int64_t capacity;
    PackedMatMulRhs head;
    std::vector<DecoderLayer> layers;
    std::int64_t head_width, kv_width, group_size;
    float attention_scale;

    DecoderWeights(PackedCheckpoint& reader, const mpfx::ModelConfig& c)
        : segments(reader.segments), embedding(reader.tensor({c.vocabulary, c.hidden})), norm(reader.tensor({c.hidden})),
          llama(reader.options), capacity(reader.options.capacity),
          head(reader.matrix(c.hidden, c.vocabulary, Projection::Head)),
          head_width(c.head_dimension()), kv_width(c.kv_width()), group_size(c.heads / c.kv_heads),
          attention_scale(static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_width)))) {
        layers.reserve(c.layers);
        for (int i = 0; i < c.layers; ++i) {
            if (segments) reader.segments->boundaries.push_back(segments->blocks.size());
            layers.emplace_back(reader, c, i);
        }
        if (segments) reader.segments->boundaries.push_back(segments->blocks.size());
    }

    DecoderWeights(const Graph& g, DecoderConfig config, bool legacy,
                   std::optional<LlamaOptions> options = std::nullopt)
        : embedding(parameter(g, "embedding", {inferred, inferred})),
          norm(parameter(g, legacy ? "norm_scale" : "final_norm_scale", {hidden_width()})),
          llama(options),
          head(parameter(g, "lm_head", {hidden_width(), embedding.shape()[0]}), false,
               head_layout(options),
               options ? options->int8.group_size : PackedMatMulRhs::quant_group) {
        if (config.layers <= 0 || config.heads <= 0 || hidden_width() % config.heads != 0)
            throw std::invalid_argument("invalid decoder layer count or attention heads");
        const auto kv_heads = config.kv_heads.value_or(config.heads);
        if (kv_heads <= 0 || config.heads % kv_heads != 0)
            throw std::invalid_argument("KV head count must be a positive divisor of query heads");
        head_width = hidden_width() / config.heads;
        if (llama) {
            if (head_width % 2 || llama->capacity <= 0 ||
                !std::isfinite(llama->rms_epsilon) || llama->rms_epsilon <= 0 ||
                !std::isfinite(llama->rope_theta) || llama->rope_theta <= 1)
                throw std::invalid_argument("invalid Llama head width, capacity, epsilon or theta");
            capacity = llama->capacity;
        } else {
            position.emplace(parameter(g, "position", {inferred, hidden_width()}));
            capacity = position->shape()[0];
        }
        group_size = config.heads / kv_heads;
        kv_width = kv_heads * head_width;
        attention_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_width)));
        const auto layout = llama ? llama->layout : WeightLayout::RowMajor;

        std::int64_t f = inferred;
        for (std::int64_t i = 0; i < config.layers; ++i) {
            const auto prefix = legacy ? "" : "layers." + std::to_string(i) + ".";
            LayerPrecision mask{};
            if (llama && !llama->int4.int8_layers.empty()) mask = llama->int4.int8_layers[i];
            if (llama && llama->int4.int8_attention)
                std::fill_n(mask.begin(), static_cast<std::size_t>(Projection::Up), true);
            layers.emplace_back(g, prefix, hidden_width(), kv_width, f, llama.has_value(),
                                layout, llama ? llama->int8.group_size : PackedMatMulRhs::quant_group,
                                mask);
            if (layout == WeightLayout::Int4K4) {
                auto& layer = layers.back();
                for (auto* w : {&layer.query, &layer.key, &layer.value, &layer.output,
                                &layer.up, &*layer.gate, &layer.down})
                    if (w->layout() == WeightLayout::Int8Panel64) w->preinterleave_w8a8();
            }
            f = static_cast<std::int64_t>(layers.back().up.columns());
        }
        if (llama && llama->int4.int8_head) head.preinterleave_w8a8();
    }

    void normalize(Tensor& out, const Tensor& x, const Tensor& scale) const {
        if (llama) ops::rms_norm_out(out, x, scale, llama->rms_epsilon);
        else ops::layer_norm_out(out, x, scale);
    }

    std::int64_t hidden_width() const { return embedding.shape()[1]; }
};

MpfxDecoder PackedCheckpoint::load() {
    auto weights = std::make_shared<DecoderWeights>(*this, config);
    finish();
    return {config, DecoderPlan(std::move(weights))};
}

DecoderPlan::DecoderPlan(const Graph& graph)
    : weights_(std::make_shared<DecoderWeights>(graph, DecoderConfig{1, 1}, true)) {}

DecoderPlan::DecoderPlan(const Graph& graph, DecoderConfig config)
    : weights_(std::make_shared<DecoderWeights>(graph, config, false)) {}

DecoderPlan::DecoderPlan(std::shared_ptr<DecoderWeights> weights) : weights_(std::move(weights)) {}

DecoderPlan DecoderPlan::llama(const Graph& graph, DecoderConfig config, LlamaOptions options) {
    const auto& masks = options.int4.int8_layers;
    if (!masks.empty() && (config.layers <= 0 || masks.size() != static_cast<std::size_t>(config.layers)))
        throw std::invalid_argument("INT4 projection masks must match layer count");
    if ((options.int4.int8_head || options.int4.int8_attention || !masks.empty() ||
         options.int4.max_packed_bytes) && options.layout != WeightLayout::Int4K4)
        throw std::invalid_argument("INT8 overrides require Int4K4");
    if (options.int4.int8_head && options.int8.fp32_head)
        throw std::invalid_argument("conflicting INT8 and FP32 head settings");
    DecoderPlan plan(std::make_shared<DecoderWeights>(graph, config, false, options));
    if (options.int4.max_packed_bytes && plan.packed_weight_bytes() > *options.int4.max_packed_bytes)
        throw std::length_error("INT4 plan exceeds packed weight budget");
    return plan;
}

void Int4Probe::exchange(DecoderPlan& a, DecoderPlan& b, std::size_t layer, Projection kind) {
    if (a.weights_->segments || b.weights_->segments)
        throw std::logic_error("cannot exchange segmented weights");
    if (a.weights_.use_count() != 1 || b.weights_.use_count() != 1)
        throw std::logic_error("calibration requires unshared plans");
    auto matrix = [&](DecoderWeights& w) -> PackedMatMulRhs& {
        if (kind == Projection::Head) return w.head;
        auto& l = w.layers.at(layer);
        switch (kind) {
            case Projection::Query: return l.query;
            case Projection::Key: return l.key;
            case Projection::Value: return l.value;
            case Projection::Output: return l.output;
            case Projection::Up: return l.up;
            case Projection::Gate: return l.gate.value();
            case Projection::Down: return l.down;
            default: throw std::invalid_argument("invalid calibration projection");
        }
    };
    auto& x = matrix(*a.weights_);
    auto& y = matrix(*b.weights_);
    if (!x.preinterleaved() || !y.preinterleaved() || x.layout() == y.layout() ||
        x.group_size() != y.group_size() || x.inner() != y.inner() || x.columns() != y.columns())
        throw std::invalid_argument("incompatible calibration matrices");
    std::swap(x,y);
}

std::optional<Int8Options> DecoderPlan::int8_options() const noexcept {
    const auto& llama = weights_->llama;
    if (llama && llama->layout == WeightLayout::Int8Panel64) return llama->int8;
    return std::nullopt;
}

WarmupStats DecoderPlan::warmup_stats() const {
    return weights_->segments ? weights_->segments->stats() : WarmupStats{};
}

bool DecoderPlan::memory_mapped() const noexcept {
    return weights_->embedding.storage().buffer()->read_only();
}

bool DecoderPlan::preinterleaved() const noexcept {
    return weights_->layers.front().query.preinterleaved();
}

void DecoderPlan::preinterleave_w8a8() {
    if (preinterleaved()) return;
    if (!int8_options()) throw std::invalid_argument("preinterleaving requires INT8 weights");
    if (weights_.use_count() != 1)
        throw std::logic_error("prepare W8A8 before sharing the plan or creating contexts");
    for (auto& layer : weights_->layers) {
        for (auto* w : {&layer.query, &layer.key, &layer.value, &layer.output, &layer.up, &layer.down})
            w->preinterleave_w8a8();
        if (layer.gate) layer.gate->preinterleave_w8a8();
    }
    if (weights_->head.layout() == WeightLayout::Int8Panel64) weights_->head.preinterleave_w8a8();
}

std::int64_t DecoderPlan::context_limit() const noexcept {
    return weights_->capacity;
}

std::int64_t DecoderPlan::vocabulary_size() const noexcept {
    return weights_->embedding.shape()[0];
}

DecoderKvLayout DecoderPlan::kv_layout() const noexcept {
    return {weights_->layers.size(), context_limit(), weights_->kv_width};
}

std::size_t DecoderPlan::dense_kv_bytes() const {
    return kv_layout().dense_bytes();
}

std::size_t DecoderPlan::packed_weight_bytes() const noexcept {
    std::size_t total = 0;
    for (auto n : projection_bytes()) total += n;
    return total;
}

std::array<std::size_t, static_cast<std::size_t>(Projection::Count)>
DecoderPlan::projection_bytes() const noexcept {
    return weights_->projection_bytes();
}

std::array<std::size_t, static_cast<std::size_t>(Projection::Count)>
DecoderWeights::projection_bytes() const noexcept {
    std::array<std::size_t, static_cast<std::size_t>(Projection::Count)> bytes{};
    auto add = [&](Projection kind, const PackedMatMulRhs& matrix) {
        bytes[static_cast<std::size_t>(kind)] += matrix.size_bytes();
    };
    add(Projection::Head, head);
    for (const auto& layer : layers) {
        add(Projection::Query, layer.query);
        add(Projection::Key, layer.key);
        add(Projection::Value, layer.value);
        add(Projection::Output, layer.output);
        add(Projection::Up, layer.up);
        if (layer.gate) add(Projection::Gate, *layer.gate);
        add(Projection::Down, layer.down);
    }
    return bytes;
}

DecodeContext DecoderPlan::create_context(std::shared_ptr<Allocator> allocator,
                                          std::int64_t chunk_size) const {
    if (chunk_size <= 0) throw std::invalid_argument("prefill chunk size must be positive");
    return DecodeContext(weights_, std::move(allocator), std::min(chunk_size, weights_->capacity),
                         nullptr);
}

DecodeContext DecoderPlan::create_context_with_kv(std::unique_ptr<DecoderKvStorage> storage,
                                                   std::shared_ptr<Allocator> allocator,
                                                   std::int64_t chunk_size) const {
    if (!storage || chunk_size <= 0) throw std::invalid_argument("invalid decoder context options");
    const auto actual = storage->layout();
    const auto expected = kv_layout();
    if (actual.layers != expected.layers || actual.capacity != expected.capacity || actual.width != expected.width)
        throw std::invalid_argument("decoder KV layout mismatch");
    return DecodeContext(weights_, std::move(allocator), std::min(chunk_size, weights_->capacity),
                         std::move(storage));
}

DecodeContext::DecodeContext(std::shared_ptr<const DecoderWeights> weights,
                             std::shared_ptr<Allocator> allocator, std::int64_t chunk_size,
                             std::unique_ptr<DecoderKvStorage> storage)
    : weights_(std::move(weights)), kv_(std::move(storage)),
      input_({chunk_size, weights_->hidden_width()}, DataType::Float32, allocator),
      normalized_(input_.shape(), DataType::Float32, allocator),
      projection_(input_.shape(), DataType::Float32, allocator),
      residual_(input_.shape(), DataType::Float32, allocator),
      scores_({weights_->capacity}, DataType::Float32, allocator),
      probabilities_(scores_.shape(), DataType::Float32, allocator),
      up_({chunk_size, static_cast<std::int64_t>(weights_->layers.front().up.columns())}, DataType::Float32, allocator),
      activated_(up_.shape(), DataType::Float32, allocator) {
    // Preserve the original allocation order: scratch, KV, then A8 workspace.
    if (!kv_) {
        const DecoderKvLayout layout{weights_->layers.size(), weights_->capacity, weights_->kv_width};
        kv_ = make_dense_decoder_kv(layout, allocator);
    }
    if (weights_->layers.front().query.preinterleaved()) enable_w8a8();
}

void DecodeContext::set_thread_pool(std::shared_ptr<ThreadPool> pool) noexcept {
    if (pool == pool_) return;
    pool_ = std::move(pool);
    scheduler_.reset();
    resolve_teams();
}

void DecodeContext::set_projection_scheduler(std::shared_ptr<const ProjectionScheduler> scheduler) {
    if (scheduler == scheduler_) return;
    if (scheduler && scheduler->pool() != pool_)
        throw std::invalid_argument("scheduler calibrated for a different pool");
    scheduler_ = std::move(scheduler);
    if (scheduler_) {
        // The immutable plan fixes K, N, layout and scales. Cache the mean
        // per-layer cost of mixed weights, not the entire stack's size.
        const auto& layer = weights_->layers.front();
        const PackedMatMulRhs* matrices[] = {&layer.query, &layer.key, &layer.value,
            &layer.output, &layer.up, layer.gate ? &*layer.gate : nullptr, &layer.down, &weights_->head};
        auto bytes = weights_->projection_bytes();
        DecodeTeams tiles{};
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            if (i != static_cast<std::size_t>(Projection::Head)) bytes[i] /= weights_->layers.size();
            if (matrices[i]) tiles[i] = (matrices[i]->columns()+63)/64;
        }
        decisions_ = scheduler_->plan(bytes, tiles);
    }
    resolve_teams();
}

DecodeTeams DecodeContext::batch_teams(std::size_t rows) const noexcept {
    if (!scheduler_ || rows <= 1) return decode_teams_;
    const auto& layer = weights_->layers.front();
    const PackedMatMulRhs* matrices[] = {&layer.query, &layer.key, &layer.value, &layer.output,
                                       &layer.up, &*layer.gate, &layer.down, &weights_->head};
    DecodeTeams macs{}, tiles{};
    for (std::size_t i = 0; i < macs.size(); ++i) {
        macs[i] = matrices[i]->columns() * matrices[i]->inner();
        tiles[i] = (matrices[i]->columns()+63)/64;
    }
    return decisions_.resolve_batch(manual_, joint_decode_, rows, pool_->size(), macs, tiles);
}

void DecodeContext::set_decode_teams(DecodeTeams teams) noexcept {
    manual_ = teams;
    resolve_teams();
}

void DecodeContext::enable_joint_decode(bool enabled) noexcept {
    joint_decode_ = enabled;
    resolve_teams();
}

void DecodeContext::resolve_teams() noexcept {
    decode_teams_ = scheduler_ ? decisions_.resolve(manual_, joint_decode_) : manual_;
}

void DecodeContext::enable_w8a8(bool enabled, W8A8Kernel kernel) {
    if (!enabled && !w8a8_) return;
    if (kernel == W8A8Kernel::Auto) kernel = default_w8a8_kernel();
    if (enabled && w8a8_ && kernel == w8a8_->kernel()) return;
    if (length_) throw std::logic_error("reset context before changing activation precision");
    if (!enabled) {
        if (weights_->layers.front().query.preinterleaved())
            throw std::logic_error("preinterleaved weights require INT8 activations");
        w8a8_.reset();
        return;
    }
    if (!weights_->llama || (weights_->llama->layout != WeightLayout::Int8Panel64 &&
                              weights_->llama->layout != WeightLayout::Int4K4))
        throw std::invalid_argument("INT8 activations require quantized decoder weights");
    w8a8_ = W8A8Workspace(input_.shape()[0], std::max(input_.shape()[1], up_.shape()[1]),
                          weights_->llama->int8.group_size, input_.allocator(), kernel);
}

Tensor DecodeContext::append(const std::vector<std::int32_t>& tokens, DecodeProfile* profile) {
    const auto mode = length_ && tokens.size() == 1 ? AppendMode::Decode : AppendMode::Prefill;
    return append(tokens, mode, profile);
}

Tensor DecodeContext::append(const std::vector<std::int32_t>& tokens, AppendMode mode,
                             DecodeProfile* profile) {
    return append_impl(tokens.data(), tokens.size(), mode, profile);
}

std::size_t DecodeContext::restore_prefix() {
    if (length_) throw std::logic_error("prefix restoration requires an empty context");
    const auto rows = kv_->restored_rows();
    if (rows > static_cast<std::size_t>(weights_->capacity))
        throw std::length_error("restored prefix exceeds decoder capacity");
    length_ = rows;
    return rows;
}

Tensor DecodeContext::prefill(const std::vector<std::int32_t>& tokens, DecodeProfile* profile) {
    if (length_) throw std::logic_error("prefill requires an empty context");
    return append(tokens, AppendMode::Prefill, profile);
}

Tensor DecodeContext::decode(std::int32_t token, DecodeProfile* profile) {
    return append_impl(&token, 1, AppendMode::Decode, profile);
}

void DecodeContext::attend(const DecoderKvRows& prefix, const Tensor& query, Tensor& mixed,
                           std::int64_t visible, DecodeProfile* profile) {
    const auto& w = *weights_;
    const auto d = w.head_width;
    auto scores = scores_.narrow(0, 0, visible).view({1, visible});
    auto probabilities = probabilities_.narrow(0, 0, visible).view({1, visible});
    const auto& keys = prefix.keys;
    const auto& values = prefix.values;
    // One strided K/V view per group. Only Q and the output advance per head.
    std::int64_t offset = 0;
    for (std::int64_t kv = 0; kv < w.kv_width; kv += d) {
        auto k = keys.narrow(1, kv, d);
        k.transpose(0, 1);
        auto v = values.narrow(1, kv, d);
        for (std::int64_t q = 0; q < w.group_size; ++q, offset += d) {
            matmul_strided(query.narrow(1, offset, d), k, scores);
            for (std::size_t j = 0; j < scores.numel(); ++j) scores.at(j) *= w.attention_scale;
            StageTimer softmax(profile);
            ops::softmax_out(probabilities, scores);
            softmax.finish(&DecodeProfile::softmax_ns);
            auto out = mixed.narrow(0, offset, d).view({1, d});
            matmul_strided(probabilities, v, out);
        }
    }
}

namespace {
template<class Normalize>
void attend_head(const DecoderWeights& w, DecoderKvSegments spans, std::int64_t visible,
                 std::int64_t query_head, const float* head, float* out, float* logits,
                 Normalize normalize) {
    const auto d = w.head_width;
    const auto kv = (query_head / w.group_size) * d;
    std::int64_t pos = 0;
    for (std::size_t i = 0; pos < visible; ++i) {
        const auto& span = spans.data[i];
        const auto rows = std::min(span.rows, visible - pos);
        for (std::int64_t r = 0; r < rows; ++r) {
            const float* key = span.keys + r*w.kv_width + kv;
            float dot = 0.f;
            for (std::int64_t j = 0; j < d; ++j) {
#if defined(__FMA__) && defined(__GNUC__)
                // Native GCC contracts strided Dense QK into scalar FMAs.
                // A contiguous vectorized reduction otherwise rounds the
                // products separately before adding them in order.
                dot = std::fma(head[j], key[j], dot);
#else
                dot += head[j] * key[j];
#endif
            }
            logits[pos++] = dot * w.attention_scale;
        }
    }

    // One normalization over the causal history, never one per page.
    const float* weights = normalize();

    // Carry each FP32 accumulator across pages in logical token order.
    std::fill_n(out, d, 0.f);
    pos = 0;
    for (std::size_t i = 0; pos < visible; ++i) {
        const auto& span = spans.data[i];
        const auto rows = std::min(span.rows, visible - pos);
        for (std::int64_t r = 0; r < rows; ++r) {
            const float* value = span.values + r*w.kv_width + kv;
            const float p = weights[pos++];
            for (std::int64_t j = 0; j < d; ++j) out[j] += p * value[j];
        }
    }
}

// Rotate one contiguous row with the split-half convention used by rope_out.
void rotate_heads(float* data, std::size_t width, const float* cs, std::size_t dim) {
    const auto half = dim / 2;
    for (std::size_t h = 0; h < width; h += dim) {
        float* lo = data+h;
        float* hi = lo+half;
        std::size_t j = 0;
#if defined(__AVX2__)
        for (; j+8 <= half; j+=8) {
            const auto a = _mm256_loadu_ps(lo+j);
            const auto b = _mm256_loadu_ps(hi+j);
            const auto c = _mm256_loadu_ps(cs+j);
            const auto s = _mm256_loadu_ps(cs+half+j);
#if defined(__FMA__) && defined(__GNUC__)
            // Native GCC evaluates the sine product first in rope_out.
            // Intrinsics alone can otherwise contract the opposite product.
            _mm256_storeu_ps(lo+j, _mm256_fmsub_ps(a,c,_mm256_mul_ps(b,s)));
            _mm256_storeu_ps(hi+j, _mm256_fmadd_ps(b,c,_mm256_mul_ps(a,s)));
#else
            _mm256_storeu_ps(lo+j, _mm256_sub_ps(_mm256_mul_ps(a,c), _mm256_mul_ps(b,s)));
            _mm256_storeu_ps(hi+j, _mm256_add_ps(_mm256_mul_ps(b,c), _mm256_mul_ps(a,s)));
#endif
        }
#endif
        for (; j < half; ++j) {
            const float a = lo[j], b = hi[j], c = cs[j], s = cs[half+j];
#if defined(__FMA__) && defined(__GNUC__)
            lo[j] = std::fma(a,c,-(b*s));
            hi[j] = std::fma(b,c,a*s);
#else
            lo[j] = a*c - b*s;
            hi[j] = b*c + a*s;
#endif
        }
    }
}

// One contiguous row, with the same reduction order as softmax_out.
void normalize_scores(float* row, std::int64_t n) {
    float maximum = row[0];
    for (std::int64_t i = 1; i < n; ++i) maximum = std::max(maximum, row[i]);
    float denominator = 0.f;
    for (std::int64_t i = 0; i < n; ++i) {
        row[i] = std::exp(row[i] - maximum);
        denominator += row[i];
    }
    for (std::int64_t i = 0; i < n; ++i) row[i] /= denominator;
}
} // namespace

void DecodeContext::attend_segments(DecoderKvSegments spans, const Tensor& query, Tensor& mixed,
                                    std::int64_t visible, DecodeProfile* profile) {
    const auto& w = *weights_;
    const auto d = w.head_width;
    auto scores = scores_.narrow(0, 0, visible).view({1, visible});
    auto probabilities = probabilities_.narrow(0, 0, visible).view({1, visible});
    auto* logits = scores.data_f32();
    for (std::int64_t offset = 0; offset < w.hidden_width(); offset += d) {
        attend_head(w, spans, visible, offset / d, query.data_f32() + offset,
                    mixed.data_f32() + offset, logits, [&] {
            StageTimer softmax(profile);
            ops::softmax_out(probabilities, scores);
            softmax.finish(&DecodeProfile::softmax_ns);
            return probabilities.data_f32();
        });
    }
}

void DecodeContext::attend_parallel(AttentionWorkspace& scratch, const Tensor& queries,
                                    Tensor& output, std::size_t team, DecodeProfile* profile, bool prefill) {
    const auto& w = *weights_;
    const auto heads = static_cast<std::size_t>(w.hidden_width() / w.head_width);
    const auto count = static_cast<std::size_t>(queries.shape()[0]) * heads;
    const auto* input = queries.data_f32();
    auto* mixed = output.data_f32();
    auto* scores = scratch.scores.data_f32();
    const auto stride = scratch.scores.shape()[1];
    // Prefill traverses expensive queries first. Claim a whole GQA group
    // when enough groups remain to keep the team busy. Each head retains
    // its own output and logical KV reduction order.
    const bool balance = prefill || (pool_->load_aware() && count >= team*4 &&
        std::any_of(scratch.rows.begin(), scratch.rows.begin()+queries.shape()[0],
                    [](const auto& row) { return row.visible >= 256; }));
    const std::size_t group = prefill && count / w.group_size >= team*4 ? w.group_size : 1;
    std::atomic<std::size_t> next{0};
    auto run = [&](std::size_t first, std::size_t last) {
        for (auto lane = first; lane < last; ++lane) {
            auto* logits = scores + lane * stride;
            DecodeProfile local;
            auto claim = [&] { return next.fetch_add(group, std::memory_order_relaxed); };
            for (auto task = balance ? claim() : lane; task < count;
                 task = balance ? claim() : task + team) {
                const auto token = task / heads;
                const auto& row = scratch.rows[prefill ? scratch.queries[token].request : token];
                const auto visible = prefill ? scratch.queries[token].visible : row.visible;
                const auto index = prefill ? scratch.queries[token].row : token;
                const DecoderKvSegments spans{row.spans.data(), row.spans.size()};
                const auto first_head = task % heads;
                for (auto h = first_head; h < first_head+group; ++h) {
                    const auto offset = (index*heads+h)*w.head_width;
                    attend_head(w, spans, visible, h, input+offset, mixed+offset, logits, [&] {
                        StageTimer softmax(profile ? &local : nullptr);
                        normalize_scores(logits, visible);
                        softmax.finish(&DecodeProfile::softmax_ns);
                        return logits;
                    });
                }
            }
            if (profile) scratch.softmax_ns[lane] = local.softmax_ns;
        }
    };
    pool_->parallel_for(team, run, team);
    if (profile) {
        profile->attention_threads = std::max(profile->attention_threads, team);
        // Concurrent lane times overlap. Report the largest lane subtotal.
        profile->softmax_ns += *std::max_element(scratch.softmax_ns.begin(), scratch.softmax_ns.begin()+team);
    }
}

void DecodeContext::project_w8a8(W8A8Workspace& activations, Projection projection, const PackedMatMulRhs& weights,
                                  Tensor& output, std::size_t team, DecodeProfile* profile, W8A8Tile tile, bool balance) {
    const auto index = static_cast<std::size_t>(projection);
    using Clock = std::chrono::steady_clock;
    const auto start = profile ? Clock::now() : Clock::time_point{};
    if (balance) activations.project_joint({{weights,output,team}},*pool_,tile,true);
    else activations.project(weights, output, pool_.get(), team, tile);
    if (profile)
        profile->projection_ns[index] +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void DecodeContext::forward_chunk(DecodeContext& sequence, const std::int32_t* tokens, std::int64_t pos, std::int64_t rows,
                                  AppendMode mode, DecodeProfile* profile, Batch* batch, DecodeBatchProfile* trace) {
    auto& a8 = batch ? batch->scratch.activations_ : w8a8_;
    StageTimer timer(profile);
    if (profile) {
        ++profile->chunks;
        profile->layer_batches += weights_->layers.size();
    }
    const auto& w = *weights_;
    const auto d = w.head_width;
    auto& scratch = batch ? batch->scratch.attention_ : attention_;
    std::size_t attention_team = 0;
    const bool prefill = mode==AppendMode::Prefill && batch && batch->chunks && batch->policy.parallel_attention;
    const bool bulk = mode==AppendMode::Prefill && batch && batch->chunks && batch->policy.optimize_operators;
    const bool decode = mode==AppendMode::Decode && (batch || rows==1);
    if ((prefill || decode) && parallel_attention_ && pool_ && pool_->size()>1 &&
        a8 && w.llama->layout==WeightLayout::Int8Panel64) {
        const auto requests = prefill ? batch->scratch.offsets_.size()-1 : std::size_t(rows);
        const auto heads = static_cast<std::size_t>(w.hidden_width()/d);
        const auto lanes = std::min({pool_->size(),std::size_t{8},heads*std::size_t(rows)});
        std::size_t work = 0, longest = 0;
        bool stable = true;
        for (std::size_t j=0; j<requests; ++j) {
            auto& ctx = prefill ? *batch->chunks[j].context : batch ? *batch->items[j].context : sequence;
            if (!ctx.parallel_attention_ || !ctx.kv_->stable_attention_data()) {
                stable = false;
                break;
            }
            const auto count = prefill ? batch->chunks[j].count : 1;
            longest = std::max(longest, ctx.length_+count);
            // Saturate the triangular work estimate once even a congested
            // pool would use all lanes. Avoid overflow for very long histories.
            const auto cap = lanes*1024;
            const auto n = std::min(count,cap);
            const auto visible = n*std::min(ctx.length_,cap) + n*(n+1)/2;
            work = std::min(cap,work+std::min(visible,cap)*std::min(heads,cap));
        }
        if (stable) {
            attention_team = pool_->attention_threads(std::min(lanes,std::max<std::size_t>(1,work/256)),work);
            // Retain the original per-chunk path for tiny Prefills. The
            // single-lane Decode fast path assumes exactly one token per row.
            if (prefill && attention_team==1) attention_team=0;
            if (attention_team>1) {
                if (scratch.rows.size()<requests) scratch.rows.resize(requests);
                if (scratch.softmax_ns.size()<attention_team) scratch.softmax_ns.resize(attention_team);
                const auto pitch = static_cast<std::int64_t>((longest+63)/64*64);
                if (scratch.scores.shape().empty() || scratch.scores.shape()[0]<std::int64_t(attention_team) ||
                    scratch.scores.shape()[1]<pitch) {
                    scratch.scores = Tensor({static_cast<std::int64_t>(lanes),pitch},
                                            DataType::Float32,input_.allocator());
                }
                if (prefill) {
                    scratch.queries.clear();
                    scratch.queries.reserve(rows);
                    for (std::size_t j=0; j<requests; ++j) {
                        const auto& chunk=batch->chunks[j];
                        for (std::size_t k=0; k<chunk.count; ++k)
                            scratch.queries.push_back({j,batch->scratch.offsets_[j]+k,
                                static_cast<std::int64_t>(chunk.context->length_+k+1)});
                    }
                    std::sort(scratch.queries.begin(),scratch.queries.end(),
                              [](const auto& a,const auto& b){return a.visible>b.visible;});
                }
            }
        }
    }
    auto input = (batch ? batch->scratch.input_ : input_).narrow(0, 0, rows);
    auto normalized = (batch ? batch->scratch.hidden_ : normalized_).narrow(0, 0, rows);
    auto projection = (batch ? batch->scratch.projection_ : projection_).narrow(0, 0, rows);
    auto residual = (batch ? batch->scratch.residual_ : residual_).narrow(0, 0, rows);
    auto up = (batch ? batch->scratch.up_ : up_).narrow(0, 0, rows);
    auto activated = (batch ? batch->scratch.activated_ : activated_).narrow(0, 0, rows);
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto token = batch && batch->items ? batch->items[r].token : tokens[r];
        if (w.segments) w.segments->check(token / CheckedBlocks::rows);
        const auto embedding = w.embedding.narrow(0, token, 1);
        auto dst = input.narrow(0, r, 1);
        if (w.position) ops::add_out(dst, embedding, w.position->narrow(0, pos + r, 1));
        else std::copy_n(embedding.data<float>(), dst.numel(), dst.data<float>());
    }
    timer.finish(&DecodeProfile::embedding_ns);
    // Share one row per absolute position across requests when the window
    // is compact. Sparse histories instead use packed token offsets, so a
    // single long prefix never forces a context-sized allocation.
    std::size_t origin = 0;
    bool packed_angles = false;
    if (bulk) {
        const auto& offsets = batch->scratch.offsets_;
        origin = batch->chunks[0].context->length_;
        std::size_t end = 0;
        for (std::size_t j=0; j+1<offsets.size(); ++j) {
            const auto& chunk = batch->chunks[j];
            origin = std::min(origin,chunk.context->length_);
            end = std::max(end,chunk.context->length_+chunk.count);
        }
        packed_angles = end-origin > std::size_t(rows);
        const auto size = packed_angles ? std::size_t(rows) : end-origin;
        scratch.rotary.resize(size*d);
        const auto half = d/2;
        for (std::int64_t k=0; k<half; ++k) {
            const float divisor = std::pow(w.llama->rope_theta,float(k)/float(half));
            auto fill = [&](std::size_t r, std::size_t position) {
                const float angle = float(position)/divisor;
                auto* cs = scratch.rotary.data()+r*d;
                cs[k] = std::cos(angle);
                cs[k+half] = std::sin(angle);
            };
            if (!packed_angles) {
                for (std::size_t r=0; r<size; ++r) fill(r,origin+r);
            } else {
                for (std::size_t j=0; j+1<offsets.size(); ++j)
                    for (auto r=offsets[j]; r<offsets[j+1]; ++r)
                        fill(r,batch->chunks[j].context->length_+(r-offsets[j]));
            }
        }
        timer.finish(&DecodeProfile::rope_ns);
    }
    auto prepare = [&](const Tensor& x) {
        if (!a8) return;
        StageTimer quantization(profile);
        a8->quantize(x,bulk ? pool_.get() : nullptr);
        quantization.finish(&DecodeProfile::quantize_ns);
        if (profile) ++profile->activation_quantizations;
    };
    auto team = [&](Projection kind) {
        const auto& teams = batch ? batch->teams : decode_teams_;
        return mode == AppendMode::Decode ? teams[static_cast<std::size_t>(kind)] : 0;
    };
    const bool joint_prefill = bulk && pool_ && pool_->size()>1 &&
                               batch->policy.dispatch!=PrefillDispatch::Separate;
    const bool balance = joint_prefill && batch->policy.dispatch==PrefillDispatch::Balanced;
    auto project = [&](Projection kind, const Tensor& x, const PackedMatMulRhs& weights, Tensor& out) {
        if (a8) project_w8a8(*a8, kind, weights, out, team(kind), profile,
                             W8A8Tile::Baseline, balance && kind==Projection::Output);
        else if (rows == 1 && use_gemv_ && weights.layout() != WeightLayout::RowMajor)
            gemv_packed_simd(x, weights, out, pool_.get());
        else if (rows > 1 && use_prefill_gemm_) prefill_packed_simd(x, weights, out, use_short_prefill_, pool_.get());
        else matmul_packed_simd(x, weights, out, {}, pool_.get());
    };
    const bool joint = joint_prefill ||
        (joint_decode_ && mode==AppendMode::Decode && a8 && pool_ && pool_->size()>1);
    auto project_ffn = [&](Projection kind, const Tensor& x, const PackedMatMulRhs& weights, Tensor& out) {
        if (bulk) project_w8a8(*a8, kind, weights, out, team(kind), profile, batch->policy.ffn_tile, balance);
        else if (!a8 && use_gemv_ && rows == 1) gemv_packed_simd(x, weights, out, pool_.get());
        else project(kind, x, weights, out);
    };
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        if (trace) {
            profile = &trace->layers[i];
            timer.redirect(profile);
        }
        // Dense weights are covered by the first successful chunk of this context.
        const bool sample = pos == 0 && w.segments && w.segments->group(i+1);
        using Clock = std::chrono::steady_clock;
        const auto begin = sample ? Clock::now() : Clock::time_point{};
        const auto& layer = w.layers[i];
        // Consume the previous Down projection before Q overwrites it.
        // Keep the next layer's weight access behind its validation barrier.
        if (bulk && i && layer.attention_norm.is_contiguous())
            ops::add_rms_norm_out(input, normalized, residual, projection,
                                  layer.attention_norm, w.llama->rms_epsilon);
        else
            w.normalize(normalized, input, layer.attention_norm);
        timer.finish(&DecodeProfile::norm_ns);
        prepare(normalized); // Shared by Q, K and V.
        if (!batch && mode==AppendMode::Prefill) timer.finish(&DecodeProfile::qkv_ns);
        auto [key_rows, value_rows] = batch
            ? DecoderKvRows{batch->scratch.keys_.narrow(0, 0, rows), batch->scratch.values_.narrow(0, 0, rows)}
            : sequence.kv_->writable(i, pos, rows);
        if (!batch && mode==AppendMode::Prefill) timer.finish(&DecodeProfile::kv_write_ns);
        if (joint) {
            StageTimer dispatch(profile);
            a8->project_joint({{layer.query, projection, team(Projection::Query)},
                                  {layer.key, key_rows, team(Projection::Key)},
                                  {layer.value, value_rows, team(Projection::Value)}}, *pool_,
                              W8A8Tile::Baseline,balance);
            dispatch.finish(&DecodeProfile::joint_qkv_ns);
            if (profile) ++profile->joint_groups;
        } else {
            project(Projection::Query, normalized, layer.query, projection);
            project(Projection::Key, normalized, layer.key, key_rows);
            project(Projection::Value, normalized, layer.value, value_rows);
        }
        timer.finish(&DecodeProfile::qkv_ns);
        auto attend_chunk = [&](DecodeContext& ctx, std::int64_t position, std::int64_t count,
                                Tensor& queries, Tensor& keys, Tensor& output, std::size_t row) {
            ctx.projected_rows_ += count;
            if (w.llama) {
                // Rotate only the incoming keys. Cached rows already encode their positions.
                if (mode == AppendMode::Decode && count == 1) {
                    if (!keys.is_contiguous() || keys.numel() != std::size_t(w.kv_width))
                        throw std::logic_error("invalid decode key row");
                    // Rebuild on every forward, including retries and reordered batches.
                    if (i == 0 && row == 0) scratch.rotary.resize(std::size_t(rows)*d);
                    auto* cs = scratch.rotary.data() + row*d;
                    if (i == 0) {
                        const auto half = d / 2;
                        for (std::int64_t j = 0; j < half; ++j) {
                            const float divisor = std::pow(w.llama->rope_theta, float(j) / float(half));
                            const float angle = float(position) / divisor;
                            cs[j] = std::cos(angle);
                            cs[half+j] = std::sin(angle);
                        }
                    }
                    rotate_heads(queries.data_f32(), queries.numel(), cs, d);
                    rotate_heads(keys.data_f32(), keys.numel(), cs, d);
                } else if (bulk && keys.is_contiguous()) {
                    const auto base = packed_angles
                        ? batch->scratch.offsets_[row]+(std::size_t(position)-ctx.length_)
                        : std::size_t(position)-origin;
                    for (std::int64_t t=0; t<count; ++t) {
                        const auto* cs = scratch.rotary.data()+(base+t)*d;
                        rotate_heads(queries.data_f32()+t*w.hidden_width(),w.hidden_width(),cs,d);
                        rotate_heads(keys.data_f32()+t*w.kv_width,w.kv_width,cs,d);
                    }
                } else {
                    ops::rope_out(queries, queries, w.hidden_width() / d, position, w.llama->rope_theta);
                    ops::rope_out(keys, keys, w.kv_width / d, position, w.llama->rope_theta);
                }
                timer.finish(&DecodeProfile::rope_ns);
            }

            // Earlier page slices have completed RoPE. Snapshot the entire
            // request only at its final slice, before another store can reuse
            // the borrowed descriptor array. Each query carries its causal end.
            if (prefill && attention_team>1 &&
                std::size_t(position+count)<ctx.length_+batch->chunks[row].count) return;
            const auto spans = ctx.kv_->segments(i, position + count);
            if (spans.count) {
                if (!spans.data) throw std::logic_error("missing KV segments");
                auto remaining = position + count;
                for (std::size_t s = 0; s < spans.count; ++s) {
                    const auto& span = spans.data[s];
                    if (!span.keys || !span.values || span.rows <= 0 || span.rows > remaining)
                        throw std::logic_error("invalid KV segment");
                    remaining -= span.rows;
                }
                if (remaining) throw std::logic_error("incomplete KV segments");
            }
            if (attention_team == 1) {
                // With no dispatch, borrowed descriptors are valid until the
                // next row. Reuse sequence scratch and skip the snapshot.
                const auto visible = position + 1;
                auto segments = spans;
                DecoderKvSegment dense{};
                if (!segments.count) {
                    const auto prefix = ctx.kv_->prefix(i, visible);
                    dense = {prefix.keys.data_f32(), prefix.values.data_f32(), visible};
                    segments = {&dense, 1};
                }
                auto* logits = scores_.data_f32();
                auto* out = output.data_f32();
                const auto* input_row = queries.data_f32();
                for (std::int64_t offset = 0; offset < w.hidden_width(); offset += d) {
                    attend_head(w, segments, visible, offset/d, input_row+offset, out+offset,
                                logits, [&] {
                        StageTimer softmax(profile);
                        normalize_scores(logits, visible);
                        softmax.finish(&DecodeProfile::softmax_ns);
                        return logits;
                    });
                }
                timer.finish(&DecodeProfile::attention_ns);
                return;
            }
            if (attention_team > 1) {
                // Snapshot descriptors on the submitting thread. Workers never
                // access the KV manager, the mutable page table or transaction.
                auto& dst = scratch.rows[row];
                dst.visible = position + count;
                if (spans.count) dst.spans.assign(spans.data, spans.data + spans.count);
                else {
                    const auto prefix = ctx.kv_->prefix(i, dst.visible);
                    dst.spans.assign(1, {prefix.keys.data_f32(), prefix.values.data_f32(), dst.visible});
                }
                timer.finish(&DecodeProfile::attention_ns);
                return;
            }
            // Q/K/V are projected for the entire chunk, but a query cannot see future rows.
            for (std::int64_t r = 0; r < count; ++r) {
                auto mixed = output.narrow(0, r, 1).view({w.hidden_width()});
                const auto visible = position + r + 1;
                auto query = queries.narrow(0, r, 1);
                if (spans.count) attend_segments(spans, query, mixed, visible, profile);
                else attend(ctx.kv_->prefix(i, visible), query, mixed, visible, profile);
            }
            timer.finish(&DecodeProfile::attention_ns);
        };
        if (batch && batch->chunks) {
            // GEMM rows are compact. Only the KV scatter needs to split at page
            // boundaries. Each query sees its own committed history and causal
            // prefix, independent of the other requests in the flat matrix.
            const auto& offsets = batch->scratch.offsets_;
            for (std::size_t j=0; j+1<offsets.size(); ++j) {
                auto& ctx = *batch->chunks[j].context;
                for (auto r=offsets[j]; r<offsets[j+1];) {
                    const auto position = ctx.length_ + (r-offsets[j]);
                    const auto remaining = offsets[j+1]-r;
                    const auto count = ctx.kv_->write_limit(position,remaining);
                    if (!count || count>remaining) throw std::logic_error("invalid prefill write limit");
                    auto dst = ctx.kv_->writable(i,position,count);
                    std::copy_n(key_rows.data_f32()+r*w.kv_width,count*w.kv_width,dst.keys.data_f32());
                    std::copy_n(value_rows.data_f32()+r*w.kv_width,count*w.kv_width,dst.values.data_f32());
                    auto query = projection.narrow(0,r,count);
                    auto mixed = normalized.narrow(0,r,count);
                    timer.finish(&DecodeProfile::kv_write_ns);
                    attend_chunk(ctx,position,count,query,dst.keys,mixed,j);
                    r += count;
                }
            }
        } else if (batch) {
            // Scatter only this layer's new K/V. Each row has its own RoPE
            // offset and page table. Consume borrowed spans before the next write.
            for (std::int64_t r = 0; r < rows; ++r) {
                auto& ctx = *batch->items[r].context;
                const auto position = static_cast<std::int64_t>(ctx.length_);
                auto dst = ctx.kv_->writable(i, position, 1);
                std::copy_n(key_rows.data<float>() + r * w.kv_width, w.kv_width, dst.keys.data<float>());
                std::copy_n(value_rows.data<float>() + r * w.kv_width, w.kv_width, dst.values.data<float>());
                auto query = projection.narrow(0, r, 1);
                auto mixed = normalized.narrow(0, r, 1);
                attend_chunk(ctx, position, 1, query, dst.keys, mixed, r);
            }
        } else {
            attend_chunk(sequence, pos, rows, projection, key_rows, normalized, 0);
        }
        if (attention_team > 1) {
            attend_parallel(scratch, projection, normalized, attention_team, profile, prefill);
            timer.finish(&DecodeProfile::attention_ns);
        }
        prepare(normalized); // Attention overwrote the normalized input.
        project(Projection::Output, normalized, layer.output, projection);
        timer.finish(&DecodeProfile::output_ns);
        if (w.llama && layer.ffn_norm.is_contiguous()) {
            // Attribute the fused stage to norm_ns. Compare norm + residual
            // across versions to include the same operations.
            ops::add_rms_norm_out(residual, normalized, input, projection,
                                  layer.ffn_norm, w.llama->rms_epsilon);
        } else {
            ops::add_out(residual, input, projection);
            timer.finish(&DecodeProfile::residual_ns);
            w.normalize(normalized, residual, layer.ffn_norm);
        }
        timer.finish(&DecodeProfile::norm_ns);
        prepare(normalized); // Shared by Up and Gate.
        if (joint && layer.gate) {
            StageTimer dispatch(profile);
            a8->project_joint({{layer.up, up, team(Projection::Up)},
                                  {*layer.gate, activated, team(Projection::Gate)}}, *pool_,
                              joint_prefill ? batch->policy.ffn_tile : W8A8Tile::Baseline,balance);
            dispatch.finish(&DecodeProfile::joint_up_gate_ns);
            if (profile) ++profile->joint_groups;
        } else {
            project_ffn(Projection::Up, normalized, layer.up, up);
            if (layer.gate) project_ffn(Projection::Gate, normalized, *layer.gate, activated);
        }
        timer.finish(&DecodeProfile::up_gate_ns);
        if (bulk && layer.gate) {
            auto activate = [&](std::size_t first, std::size_t last) {
                auto gate = activated.narrow(0,first,last-first);
                ops::swiglu_batch_out(gate,up.narrow(0,first,last-first));
            };
            if (pool_ && pool_->size()>1 && rows>1 && activated.numel()>=16384)
                pool_->parallel_for(rows,activate,std::min<std::size_t>(8,activated.numel()/8192));
            else activate(0,rows);
        } else if (layer.gate) {
            ops::swiglu_out(activated, activated, up);
        } else {
            ops::relu_out(activated, up);
        }
        timer.finish(&DecodeProfile::activation_ns);
        prepare(activated);
        project_ffn(Projection::Down, activated, layer.down, projection);
        timer.finish(&DecodeProfile::down_ns);
        if (!bulk || i+1==w.layers.size() || !w.layers[i+1].attention_norm.is_contiguous()) {
            ops::add_out(input, residual, projection);
            timer.finish(&DecodeProfile::residual_ns);
        }
        if (sample) w.segments->computed(i+1,
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count());
    }
}

Tensor DecodeContext::append_impl(const std::int32_t* tokens, std::size_t count, AppendMode mode,
                                  DecodeProfile* profile) {
    if (mode == AppendMode::Decode) {
        if (count != 1) throw std::invalid_argument("decode requires one token");
        if (!length_) throw std::logic_error("decode requires a committed prefix");
    } else if (mode != AppendMode::Prefill) {
        throw std::invalid_argument("invalid decoder append mode");
    }
    if (!count) throw std::invalid_argument("empty decoder input");
    if (count > static_cast<std::size_t>(weights_->capacity) - length_)
        throw std::length_error("decoder context capacity exceeded");
    for (std::size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= weights_->embedding.shape()[0])
            throw std::invalid_argument("invalid decoder token");

    ThreadPool::CallerBinding caller(pool_.get());
    DecodeProfile measured;
    auto* active = profile ? &measured : nullptr;
    const auto limit = static_cast<std::size_t>(input_.shape()[0]);
    kv_->begin_append(length_, tokens, count);
    struct Rollback {
        DecoderKvStorage* storage;
        ~Rollback() { if (storage) storage->rollback(); }
    } guard{kv_.get()};
    std::size_t rows = 0;
    for (std::size_t start = 0; start < count; start += rows) {
        const auto requested = std::min(limit, count - start);
        rows = kv_->write_limit(length_ + start, requested);
        if (!rows || rows > requested) throw std::logic_error("invalid KV write limit");
        forward_chunk(*this, tokens + start, static_cast<std::int64_t>(length_ + start),
                      static_cast<std::int64_t>(rows), mode, active);
    }
    StageTimer timer(active);
    auto last = normalized_.narrow(0, 0, 1);
    if (weights_->segments && !length_) weights_->segments->group(0);
    weights_->normalize(last, input_.narrow(0, static_cast<std::int64_t>(rows - 1), 1), weights_->norm);
    timer.finish(&DecodeProfile::norm_ns);
    Tensor row({1, weights_->embedding.shape()[0]}, DataType::Float32, input_.allocator());
    timer.finish(&DecodeProfile::logits_alloc_ns);
    project_logits(last, row, mode, active);
    auto logits = row.view({row.shape()[1]});
    kv_->commit();
    guard.storage = nullptr;
    if (profile) *profile = measured;
    length_ += count;  // All throwing work precedes publication.
    return logits;
}

void DecodeContext::project_logits(const Tensor& last, Tensor& row, AppendMode mode, DecodeProfile* active,
                                   Batch* batch) {
    auto* a8 = batch ? &*batch->scratch.activations_ : (w8a8_ ? &*w8a8_ : nullptr);
    StageTimer timer(active);
    if (a8 && (weights_->head.layout() == WeightLayout::Int8Panel64 ||
                  weights_->head.layout() == WeightLayout::Int4K4)) {
        StageTimer quantization(active);
        a8->quantize(last);
        quantization.finish(&DecodeProfile::quantize_ns);
        if (active) ++active->activation_quantizations;
        const auto& teams = batch ? batch->teams : decode_teams_;
        const auto team = mode == AppendMode::Decode ? teams[static_cast<std::size_t>(Projection::Head)] : 0;
        project_w8a8(*a8, Projection::Head, weights_->head, row, team, active);
    } else if (use_gemv_) gemv_packed_simd(last, weights_->head, row, pool_.get());
    else matmul_packed_simd(last, weights_->head, row, {}, pool_.get());
    timer.finish(&DecodeProfile::head_ns);
    // The projection writes a contiguous [batch, vocabulary] slice. Avoid
    // repeating Tensor indexing and dtype checks for every vocabulary entry.
    const auto* logits = row.data_f32();
    const auto count = row.numel();
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite decoder logits");
    timer.finish(&DecodeProfile::validate_ns);
}

void DecodeBatchWorkspace::ensure(DecodeContext& executor, std::size_t tokens,
                                  std::size_t requests, bool gemm) {
    const auto& plan = *executor.weights_;
    const auto vocab = plan.embedding.shape()[0];
    const auto width = plan.hidden_width();
    const auto& allocator = executor.input_.allocator();
    const bool compatible = plan_.lock()==executor.weights_ && hidden_.allocator()==allocator &&
        (!gemm || (activations_ && activations_->kernel()==executor.w8a8_->kernel()));
    const auto outputs = static_cast<std::int64_t>(requests);
    // Token scratch and request logits have separate high-water marks. Growing
    // the next Decode batch need not rebuild a large Prefill workspace.
    if (compatible && capacity_>=tokens) {
        if (logits_.shape()[0]<outputs)
            logits_ = Tensor({outputs,vocab}, DataType::Float32, allocator);
        return;
    }
    const auto n = static_cast<std::int64_t>(tokens);
    DecodeBatchWorkspace next;
    next.hidden_ = Tensor({n, width}, DataType::Float32, allocator);
    if (compatible && logits_.shape()[0]>=outputs) next.logits_ = logits_;
    else next.logits_ = Tensor({outputs,vocab}, DataType::Float32, allocator);
    if (gemm) {
        const auto f = static_cast<std::int64_t>(plan.layers.front().up.columns());
        auto matrix = [&](std::int64_t cols) { return Tensor({n, cols}, DataType::Float32, allocator); };
        next.input_ = matrix(width);
        next.projection_ = matrix(width);
        next.residual_ = matrix(width);
        next.up_ = matrix(f);
        next.activated_ = matrix(f);
        next.keys_ = matrix(plan.kv_width);
        next.values_ = matrix(plan.kv_width);
        next.activations_.emplace(n, std::max(width, f), plan.llama->int8.group_size,
                                  allocator, executor.w8a8_->kernel());
    }
    next.capacity_ = tokens;
    next.plan_ = executor.weights_;
    *this = std::move(next);
}

const float* DecodeBatchWorkspace::prefill(const std::vector<PrefillBatchChunk>& chunks,
                                           DecodeBatchProfile* trace, bool parallel_attention,
                                           bool optimize_prefill, W8A8Tile ffn_tile,
                                           PrefillDispatch dispatch) {
    if (chunks.empty() || !chunks.front().context) throw std::invalid_argument("empty prefill batch");
    auto& executor = *chunks.front().context;
    const auto& plan = *executor.weights_;
    if (!executor.w8a8_ || !plan.llama || plan.llama->layout!=WeightLayout::Int8Panel64 ||
        plan.head.layout()!=WeightLayout::Int8Panel64)
        throw std::invalid_argument("packed prefill requires W8A8 projections");
    std::unordered_set<DecodeContext*> seen;
    std::size_t total = 0;
    bool initial = false;
    for (const auto& chunk : chunks) {
        auto* ctx = chunk.context;
        if (!ctx || !seen.insert(ctx).second || !chunk.tokens || !chunk.count ||
            ctx->weights_!=executor.weights_ || ctx->pool_!=executor.pool_ ||
            ctx->w8a8_kernel()!=executor.w8a8_kernel())
            throw std::invalid_argument("invalid prefill chunk");
        if (chunk.count>static_cast<std::size_t>(plan.capacity)-ctx->length_ ||
            chunk.count>std::size_t(std::numeric_limits<std::int64_t>::max())-total)
            throw std::length_error("prefill capacity exceeded");
        for (std::size_t j=0; j<chunk.count; ++j)
            if (chunk.tokens[j]<0 || chunk.tokens[j]>=plan.embedding.shape()[0])
                throw std::invalid_argument("invalid prefill token");
        total += chunk.count;
        initial |= !ctx->length_;
    }
    ensure(executor,total,chunks.size(),true);
    offsets_.resize(chunks.size()+1);
    offsets_[0] = 0;
    tokens_.resize(total);
    for (std::size_t j=0; j<chunks.size(); ++j) {
        offsets_[j+1] = offsets_[j] + chunks[j].count;
        std::copy_n(chunks[j].tokens,chunks[j].count,tokens_.data()+offsets_[j]);
    }
    DecodeBatchProfile measured;
    if (trace) {
        measured.layers.resize(plan.layers.size());
        measured.offsets = offsets_;
    }
    auto* outer = trace ? &measured.outer : nullptr;
    const float* result = logits_.data_f32();
    ThreadPool::CallerBinding caller(executor.pool_.get());
    std::size_t staged = 0;
    try {
        for (const auto& chunk : chunks) {
            auto& ctx = *chunk.context;
            ctx.kv_->begin_append(ctx.length_,chunk.tokens,chunk.count);
            ++staged;
        }
        DecodeContext::Batch batch{*this,nullptr,{},chunks.data(),
                                   {parallel_attention,optimize_prefill,ffn_tile,dispatch}};
        executor.forward_chunk(executor,tokens_.data(),initial ? 0 : executor.length_,total,
                               AppendMode::Prefill,outer,&batch,trace ? &measured : nullptr);
        StageTimer norm(outer);
        if (initial && plan.segments) plan.segments->group(0);
        // Compact final hidden rows in place. Each source is at or after its
        // destination and no later source can be overwritten.
        const auto width = plan.hidden_width();
        auto* data = input_.data_f32();
        for (std::size_t j=0; j<chunks.size(); ++j) {
            const auto src = offsets_[j+1]-1;
            if (src!=j) std::copy_n(data+src*width,width,data+j*width);
        }
        auto last = hidden_.narrow(0,0,chunks.size());
        plan.normalize(last,input_.narrow(0,0,chunks.size()),plan.norm);
        norm.finish(&DecodeProfile::norm_ns);
        auto output = logits_.narrow(0,0,chunks.size());
        executor.project_logits(last,output,AppendMode::Prefill,outer,&batch);
    } catch (...) {
        while (staged) chunks[--staged].context->kv_->rollback();
        throw;
    }
    for (const auto& chunk : chunks) {
        chunk.context->kv_->commit();
        chunk.context->length_ += chunk.count;
    }
    if (trace) *trace = std::move(measured);
    return result;
}

const float* DecodeBatchWorkspace::decode(const std::vector<DecodeBatchRow>& rows, DecodeBatchProfile* trace) {
    if (rows.empty() || !rows.front().context) throw std::invalid_argument("empty decode batch");
    auto& executor = *rows.front().context;
    const auto& plan = *executor.weights_;
    const auto vocab = plan.embedding.shape()[0];
    std::unordered_set<DecodeContext*> seen;
    for (const auto& row : rows) {
        auto* ctx = row.context;
        if (!ctx || !seen.insert(ctx).second || !ctx->length_ ||
            ctx->length_ >= static_cast<std::size_t>(plan.capacity) || row.token < 0 || row.token >= vocab)
            throw std::invalid_argument("invalid decode row");
        if (ctx->weights_ != executor.weights_ || ctx->pool_ != executor.pool_ ||
            ctx->w8a8_kernel() != executor.w8a8_kernel() || ctx->decode_teams_ != executor.decode_teams_ ||
            ctx->parallel_attention_ != executor.parallel_attention_ ||
            ctx->joint_decode_ != executor.joint_decode_ || ctx->use_gemv_ != executor.use_gemv_)
            throw std::invalid_argument("incompatible decode contexts");
    }

    const auto n = static_cast<std::int64_t>(rows.size());
    const bool gemm = n > 1 && executor.w8a8_ && plan.llama->layout == WeightLayout::Int8Panel64 &&
                      plan.head.layout() == WeightLayout::Int8Panel64;
    ensure(executor, rows.size(), rows.size(), gemm);
    const auto teams = gemm ? executor.batch_teams(rows.size()) : executor.decode_teams_;
    if (gemm) {
        for (const auto& row : rows)
            if (row.context->batch_teams(rows.size()) != teams)
                throw std::invalid_argument("incompatible batch thread settings");
    }
    DecodeBatchProfile measured;
    if (trace) {
        measured.layers.resize(plan.layers.size());
        measured.teams = teams;
    }
    auto* outer = trace ? &measured.outer : nullptr;
    auto* active = trace ? &measured : nullptr;
    const float* result = logits_.data_f32();
    ThreadPool::CallerBinding caller(executor.pool_.get());
    std::size_t staged = 0;
    try {
        // Claim prepared transactions in scheduler order before any batched projection.
        for (const auto& item : rows) {
            auto& ctx = *item.context;
            ctx.kv_->begin_append(ctx.length_, &item.token, 1);
            ++staged;
            if (ctx.kv_->write_limit(ctx.length_,1)!=1)
                throw std::logic_error("invalid decode write limit");
            if (gemm) continue;
            executor.forward_chunk(ctx, &item.token, static_cast<std::int64_t>(ctx.length_),
                                   1, AppendMode::Decode, outer, nullptr, active);
            StageTimer norm(outer);
            auto last = hidden_.narrow(0,static_cast<std::int64_t>(staged-1),1);
            plan.normalize(last,executor.input_.narrow(0,0,1),plan.norm);
            norm.finish(&DecodeProfile::norm_ns);
        }
        if (gemm) {
            DecodeContext::Batch batch{*this, rows.data(), teams};
            executor.forward_chunk(executor, nullptr, static_cast<std::int64_t>(executor.length_),
                                   n, AppendMode::Decode, outer, &batch, active);
            StageTimer norm(outer);
            auto last = hidden_.narrow(0, 0, n);
            auto output = logits_.narrow(0, 0, n);
            plan.normalize(last, input_.narrow(0, 0, n), plan.norm);
            norm.finish(&DecodeProfile::norm_ns);
            executor.project_logits(last, output, AppendMode::Decode, outer, &batch);
        } else {
            for (std::int64_t i = 0; i < n; ++i) {
                auto output = logits_.narrow(0,i,1);
                executor.project_logits(hidden_.narrow(0,i,1),output,AppendMode::Decode,outer);
            }
        }
    } catch (...) {
        while (staged) rows[--staged].context->kv_->rollback();
        throw;
    }
    for (const auto& row : rows) {
        row.context->kv_->commit();
        ++row.context->length_;
    }
    if (trace) *trace = std::move(measured);
    return result;
}

}  // namespace tinyinfer::cpu
