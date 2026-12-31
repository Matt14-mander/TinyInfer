#include "decoder_weights.h"
#include "int4_probe.h"
#include "packed_checkpoint.h"
#include "tinyinfer/ops/basic_ops.h"
#include "tinyinfer/ops/rms_norm.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tinyinfer::cpu {

namespace {
// Unconstrained dimensions are inferred from the first weight that defines them.
constexpr std::int64_t inferred = -1;

const Tensor& parameter(const Graph& graph, const std::string& name, const Shape& shape) {
    for (const auto& v : graph.values()) {
        if (v.name != name)
            continue;
        if (!graph.is_constant(v.id) || v.spec.dtype != DataType::Float32 ||
            v.spec.shape.size() != shape.size())
            break;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (v.spec.shape[i] <= 0 || (shape[i] != inferred && v.spec.shape[i] != shape[i]))
                throw std::invalid_argument(std::string("incompatible decoder dimension: ") + name);
        }
        return graph.constant(v.id);
    }
    throw std::invalid_argument(std::string("missing or incompatible decoder parameter: ") + name);
}

WeightLayout layer_layout(WeightLayout base, const LayerPrecision& mask, Projection kind) {
    return mask[static_cast<std::size_t>(kind)] ? WeightLayout::Int8Panel64 : base;
}

WeightLayout head_layout(const std::optional<LlamaOptions>& options) {
    if (!options)
        return WeightLayout::RowMajor;
    if (options->int4.int8_head)
        return WeightLayout::Int8Panel64;
    if (options->int8.fp32_head &&
        (options->layout == WeightLayout::Int8Panel64 || options->layout == WeightLayout::Int4K4))
        return WeightLayout::Panel64;
    return options->layout;
}

} // namespace

DecoderLayer::DecoderLayer(PackedCheckpoint& reader, const mpfx::ModelConfig& c, std::size_t layer)
    : attention_norm(reader.tensor({c.hidden})), ffn_norm(reader.tensor({c.hidden})),
      query(reader.matrix(c.hidden, c.hidden, Projection::Query, layer)),
      key(reader.matrix(c.hidden, c.kv_width(), Projection::Key, layer)),
      value(reader.matrix(c.hidden, c.kv_width(), Projection::Value, layer)),
      output(reader.matrix(c.hidden, c.hidden, Projection::Output, layer)),
      up(reader.matrix(c.hidden, c.intermediate, Projection::Up, layer)),
      down(reader.matrix(c.intermediate, c.hidden, Projection::Down, layer)),
      gate(reader.matrix(c.hidden, c.intermediate, Projection::Gate, layer)) {}

DecoderLayer::DecoderLayer(const Graph& g,
                           const std::string& prefix,
                           std::int64_t h,
                           std::int64_t kv_width,
                           std::int64_t f,
                           bool gated,
                           WeightLayout layout,
                           std::size_t group_size,
                           const LayerPrecision& mask)
    : attention_norm(
          parameter(g, prefix.empty() ? "norm_scale" : prefix + "attention_norm_scale", {h})),
      ffn_norm(parameter(g, prefix.empty() ? "norm_scale" : prefix + "ffn_norm_scale", {h})),
      query(parameter(g, prefix + "query_weight", {h, h}),
            false,
            layer_layout(layout, mask, Projection::Query),
            group_size),
      key(parameter(g, prefix + "key_weight", {h, kv_width}),
          false,
          layer_layout(layout, mask, Projection::Key),
          group_size),
      value(parameter(g, prefix + "value_weight", {h, kv_width}),
            false,
            layer_layout(layout, mask, Projection::Value),
            group_size),
      output(parameter(g, prefix + "out_weight", {h, h}),
             false,
             layer_layout(layout, mask, Projection::Output),
             group_size),
      up(parameter(g, prefix + "up_weight", {h, f}),
         false,
         layer_layout(layout, mask, Projection::Up),
         group_size),
      down(parameter(g, prefix + "down_weight", {static_cast<std::int64_t>(up.columns()), h}),
           false,
           layer_layout(layout, mask, Projection::Down),
           group_size) {
    if (gated)
        gate.emplace(
            parameter(g, prefix + "gate_weight", {h, static_cast<std::int64_t>(up.columns())}),
            false,
            layer_layout(layout, mask, Projection::Gate),
            group_size);
}

DecoderWeights::DecoderWeights(PackedCheckpoint& reader, const mpfx::ModelConfig& c)
    : segments(reader.segments), embedding(reader.tensor({c.vocabulary, c.hidden})),
      norm(reader.tensor({c.hidden})), llama(reader.options), capacity(reader.options.capacity),
      head(reader.matrix(c.hidden, c.vocabulary, Projection::Head)), head_width(c.head_dimension()),
      kv_width(c.kv_width()), group_size(c.heads / c.kv_heads),
      attention_scale(static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_width)))) {
    layers.reserve(c.layers);
    for (int i = 0; i < c.layers; ++i) {
        if (segments)
            reader.segments->boundaries.push_back(segments->blocks.size());
        layers.emplace_back(reader, c, i);
    }
    if (segments)
        reader.segments->boundaries.push_back(segments->blocks.size());
}

DecoderWeights::DecoderWeights(const Graph& g,
                               DecoderConfig config,
                               bool legacy,
                               std::optional<LlamaOptions> options)
    : embedding(parameter(g, "embedding", {inferred, inferred})),
      norm(parameter(g, legacy ? "norm_scale" : "final_norm_scale", {hidden_width()})),
      llama(options), head(parameter(g, "lm_head", {hidden_width(), embedding.shape()[0]}),
                           false,
                           head_layout(options),
                           options ? options->int8.group_size : PackedMatMulRhs::quant_group) {
    if (config.layers <= 0 || config.heads <= 0 || hidden_width() % config.heads != 0)
        throw std::invalid_argument("invalid decoder layer count or attention heads");
    const auto kv_heads = config.kv_heads.value_or(config.heads);
    if (kv_heads <= 0 || config.heads % kv_heads != 0)
        throw std::invalid_argument("KV head count must be a positive divisor of query heads");
    head_width = hidden_width() / config.heads;
    if (llama) {
        if (head_width % 2 || llama->capacity <= 0 || !std::isfinite(llama->rms_epsilon) ||
            llama->rms_epsilon <= 0 || !std::isfinite(llama->rope_theta) || llama->rope_theta <= 1)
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
        if (llama && !llama->int4.int8_layers.empty())
            mask = llama->int4.int8_layers[i];
        if (llama && llama->int4.int8_attention)
            std::fill_n(mask.begin(), static_cast<std::size_t>(Projection::Up), true);
        layers.emplace_back(g,
                            prefix,
                            hidden_width(),
                            kv_width,
                            f,
                            llama.has_value(),
                            layout,
                            llama ? llama->int8.group_size : PackedMatMulRhs::quant_group,
                            mask);
        if (llama && llama->qkv_bias)
            layers.back().bias =
                DecoderLayer::QkvBias{parameter(g, prefix + "query_bias", {hidden_width()}),
                                      parameter(g, prefix + "key_bias", {kv_width}),
                                      parameter(g, prefix + "value_bias", {kv_width})};
        if (layout == WeightLayout::Int4K4) {
            auto& layer = layers.back();
            for (auto* w : {&layer.query,
                            &layer.key,
                            &layer.value,
                            &layer.output,
                            &layer.up,
                            &*layer.gate,
                            &layer.down})
                if (w->layout() == WeightLayout::Int8Panel64)
                    w->preinterleave_w8a8();
        }
        f = static_cast<std::int64_t>(layers.back().up.columns());
    }
    if (llama && llama->int4.int8_head)
        head.preinterleave_w8a8();
}

void DecoderWeights::normalize(Tensor& out, const Tensor& x, const Tensor& scale) const {
    if (llama)
        ops::rms_norm_out(out, x, scale, llama->rms_epsilon);
    else
        ops::layer_norm_out(out, x, scale);
}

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
    if (!masks.empty() &&
        (config.layers <= 0 || masks.size() != static_cast<std::size_t>(config.layers)))
        throw std::invalid_argument("INT4 projection masks must match layer count");
    if ((options.int4.int8_head || options.int4.int8_attention || !masks.empty() ||
         options.int4.max_packed_bytes) &&
        options.layout != WeightLayout::Int4K4)
        throw std::invalid_argument("INT8 overrides require Int4K4");
    if (options.int4.int8_head && options.int8.fp32_head)
        throw std::invalid_argument("conflicting INT8 and FP32 head settings");
    DecoderPlan plan(std::make_shared<DecoderWeights>(graph, config, false, options));
    if (options.int4.max_packed_bytes &&
        plan.packed_weight_bytes() > *options.int4.max_packed_bytes)
        throw std::length_error("INT4 plan exceeds packed weight budget");
    return plan;
}

void Int4Probe::exchange(DecoderPlan& a, DecoderPlan& b, std::size_t layer, Projection kind) {
    if (a.weights_->segments || b.weights_->segments)
        throw std::logic_error("cannot exchange segmented weights");
    if (a.weights_.use_count() != 1 || b.weights_.use_count() != 1)
        throw std::logic_error("calibration requires unshared plans");
    auto matrix = [&](DecoderWeights& w) -> PackedMatMulRhs& {
        if (kind == Projection::Head)
            return w.head;
        auto& l = w.layers.at(layer);
        switch (kind) {
        case Projection::Query:
            return l.query;
        case Projection::Key:
            return l.key;
        case Projection::Value:
            return l.value;
        case Projection::Output:
            return l.output;
        case Projection::Up:
            return l.up;
        case Projection::Gate:
            return l.gate.value();
        case Projection::Down:
            return l.down;
        default:
            throw std::invalid_argument("invalid calibration projection");
        }
    };
    auto& x = matrix(*a.weights_);
    auto& y = matrix(*b.weights_);
    if (!x.preinterleaved() || !y.preinterleaved() || x.layout() == y.layout() ||
        x.group_size() != y.group_size() || x.inner() != y.inner() || x.columns() != y.columns())
        throw std::invalid_argument("incompatible calibration matrices");
    std::swap(x, y);
}

std::optional<Int8Options> DecoderPlan::int8_options() const noexcept {
    const auto& llama = weights_->llama;
    if (llama && llama->layout == WeightLayout::Int8Panel64)
        return llama->int8;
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
    if (preinterleaved())
        return;
    if (!int8_options())
        throw std::invalid_argument("preinterleaving requires INT8 weights");
    if (weights_.use_count() != 1)
        throw std::logic_error("prepare W8A8 before sharing the plan or creating contexts");
    for (auto& layer : weights_->layers) {
        for (auto* w :
             {&layer.query, &layer.key, &layer.value, &layer.output, &layer.up, &layer.down})
            w->preinterleave_w8a8();
        if (layer.gate)
            layer.gate->preinterleave_w8a8();
    }
    if (weights_->head.layout() == WeightLayout::Int8Panel64)
        weights_->head.preinterleave_w8a8();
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
    for (auto n : projection_bytes())
        total += n;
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
        if (layer.gate)
            add(Projection::Gate, *layer.gate);
        add(Projection::Down, layer.down);
    }
    return bytes;
}

DecodeContext DecoderPlan::create_context(std::shared_ptr<Allocator> allocator,
                                          std::int64_t chunk_size) const {
    if (chunk_size <= 0)
        throw std::invalid_argument("prefill chunk size must be positive");
    return DecodeContext(
        weights_, std::move(allocator), std::min(chunk_size, weights_->capacity), nullptr);
}

DecodeContext DecoderPlan::create_context_with_kv(std::unique_ptr<DecoderKvStorage> storage,
                                                  std::shared_ptr<Allocator> allocator,
                                                  std::int64_t chunk_size) const {
    if (!storage || chunk_size <= 0)
        throw std::invalid_argument("invalid decoder context options");
    const auto actual = storage->layout();
    const auto expected = kv_layout();
    if (actual.layers != expected.layers || actual.capacity != expected.capacity ||
        actual.width != expected.width)
        throw std::invalid_argument("decoder KV layout mismatch");
    return DecodeContext(weights_,
                         std::move(allocator),
                         std::min(chunk_size, weights_->capacity),
                         std::move(storage));
}

} // namespace tinyinfer::cpu
