#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/ops/basic_ops.h"

#include "tinyinfer/ops/rms_norm.h"
#include "tinyinfer/ops/rope.h"
#include "tinyinfer/ops/swiglu.h"

#include <algorithm>
#include <cmath>

namespace tinyinfer::cpu {
namespace {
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

struct DecoderLayer {
    Tensor attention_norm, ffn_norm;
    PackedMatMulRhs query, key, value, output, up, down;

    std::optional<PackedMatMulRhs> gate;

    DecoderLayer(const Graph& g, const std::string& prefix, std::int64_t h,
                 std::int64_t kv_width, std::int64_t f, bool gated)
        : attention_norm(parameter(g, prefix.empty() ? "norm_scale" : prefix + "attention_norm_scale", {h})),
          ffn_norm(parameter(g, prefix.empty() ? "norm_scale" : prefix + "ffn_norm_scale", {h})),
          query(parameter(g, prefix + "query_weight", {h, h})),
          key(parameter(g, prefix + "key_weight", {h, kv_width})),
          value(parameter(g, prefix + "value_weight", {h, kv_width})),
          output(parameter(g, prefix + "out_weight", {h, h})),
          up(parameter(g, prefix + "up_weight", {h, f})),
          down(parameter(g, prefix + "down_weight", {static_cast<std::int64_t>(up.columns()), h})) {
        if (gated)
            gate.emplace(parameter(g, prefix + "gate_weight", {h, static_cast<std::int64_t>(up.columns())}));
    }
};

struct DecoderWeights {
    Tensor embedding, norm;
    std::optional<Tensor> position;
    std::optional<LlamaOptions> llama;
    std::int64_t capacity;
    PackedMatMulRhs head;
    std::vector<DecoderLayer> layers;
    std::int64_t head_width, kv_width, group_size;
    float attention_scale;

    DecoderWeights(const Graph& g, DecoderConfig config, bool legacy,
                   std::optional<LlamaOptions> options = std::nullopt)
        : embedding(parameter(g, "embedding", {inferred, inferred})),
          norm(parameter(g, legacy ? "norm_scale" : "final_norm_scale", {hidden_width()})),
          llama(options),
          head(parameter(g, "lm_head", {hidden_width(), embedding.shape()[0]})) {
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
        std::int64_t f = inferred;
        for (std::int64_t i = 0; i < config.layers; ++i) {
            const auto prefix = legacy ? "" : "layers." + std::to_string(i) + ".";
            layers.emplace_back(g, prefix, hidden_width(), kv_width, f, llama.has_value());
            f = static_cast<std::int64_t>(layers.back().up.columns());
        }
    }

    void normalize(Tensor& out, const Tensor& x, const Tensor& scale) const {
        if (llama) ops::rms_norm_out(out, x, scale, llama->rms_epsilon);
        else ops::layer_norm_out(out, x, scale);
    }

    std::int64_t hidden_width() const { return embedding.shape()[1]; }
};

DecoderPlan::DecoderPlan(const Graph& graph)
    : weights_(std::make_shared<DecoderWeights>(graph, DecoderConfig{1, 1}, true)) {}

DecoderPlan::DecoderPlan(const Graph& graph, DecoderConfig config)
    : weights_(std::make_shared<DecoderWeights>(graph, config, false)) {}

DecoderPlan::DecoderPlan(std::shared_ptr<const DecoderWeights> weights) : weights_(std::move(weights)) {}

DecoderPlan DecoderPlan::llama(const Graph& graph, DecoderConfig config, LlamaOptions options) {
    return DecoderPlan(std::make_shared<DecoderWeights>(graph, config, false, options));
}

DecodeContext DecoderPlan::create_context(std::shared_ptr<Allocator> allocator) const {
    return DecodeContext(weights_, std::move(allocator));
}

DecodeContext::DecodeContext(std::shared_ptr<const DecoderWeights> weights,
                             std::shared_ptr<Allocator> allocator)
    : weights_(std::move(weights)),
      input_({1, weights_->hidden_width()}, DataType::Float32, allocator),
      normalized_(input_.shape(), DataType::Float32, allocator),
      projection_(input_.shape(), DataType::Float32, allocator),
      residual_(input_.shape(), DataType::Float32, allocator),
      scores_({weights_->capacity}, DataType::Float32, allocator),
      probabilities_(scores_.shape(), DataType::Float32, allocator),
      up_({1, static_cast<std::int64_t>(weights_->layers.front().up.columns())}, DataType::Float32, allocator),
      activated_(up_.shape(), DataType::Float32, allocator) {
    const Shape kv_shape{weights_->capacity, weights_->kv_width};
    cache_.reserve(weights_->layers.size());
    for (std::size_t i = 0; i < weights_->layers.size(); ++i) {
        cache_.push_back({Tensor(kv_shape, DataType::Float32, allocator),
                          Tensor(kv_shape, DataType::Float32, allocator)});
    }
}

Tensor DecodeContext::prefill(const std::vector<std::int32_t>& tokens) {
    if (length_) throw std::logic_error("prefill requires an empty context");
    return append(tokens.data(), tokens.size());
}

Tensor DecodeContext::decode(std::int32_t token) {
    if (!length_) throw std::logic_error("decode requires a committed prefix");
    return append(&token, 1);
}

void DecodeContext::step(std::int32_t token, std::int64_t pos) {
    const auto& w = *weights_;
    const auto embedding = w.embedding.narrow(0, token, 1);
    if (w.position) ops::add_out(input_, embedding, w.position->narrow(0, pos, 1));
    else std::copy_n(embedding.data<float>(), input_.numel(), input_.data<float>());
    auto scores = scores_.narrow(0, 0, pos + 1).view({1, pos + 1});
    auto probabilities = probabilities_.narrow(0, 0, pos + 1).view({1, pos + 1});
    const auto d = w.head_width;
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const auto& layer = w.layers[i];
        auto& cache = cache_[i];
        w.normalize(normalized_, input_, layer.attention_norm);
        matmul_packed_simd(normalized_, layer.query, projection_);
        auto key_row = cache.keys.narrow(0, pos, 1);
        auto value_row = cache.values.narrow(0, pos, 1);
        matmul_packed_simd(normalized_, layer.key, key_row);
        matmul_packed_simd(normalized_, layer.value, value_row);
        ++projected_rows_;
        if (w.llama) {
            // Rotate only the incoming key. Cached rows already encode their positions.
            ops::rope_out(projection_, projection_, w.hidden_width() / d, pos, w.llama->rope_theta);
            ops::rope_out(key_row, key_row, w.kv_width / d, pos, w.llama->rope_theta);
        }

        // Each head normalizes over time independently. Flatten the output row
        // before slicing so each destination has canonical contiguous strides.
        auto mixed = normalized_.view({w.hidden_width()});
        auto keys = cache.keys.narrow(0, 0, pos + 1);
        auto values = cache.values.narrow(0, 0, pos + 1);
        // One strided K/V view per group. Only Q and the output advance per head.
        std::int64_t offset = 0;
        for (std::int64_t kv = 0; kv < w.kv_width; kv += d) {
            auto k = keys.narrow(1, kv, d);
            k.transpose(0, 1);
            auto v = values.narrow(1, kv, d);
            for (std::int64_t q = 0; q < w.group_size; ++q, offset += d) {
                matmul_strided(projection_.narrow(1, offset, d), k, scores);
                for (std::size_t j = 0; j < scores.numel(); ++j) scores.at(j) *= w.attention_scale;
                ops::softmax_out(probabilities, scores);
                auto out = mixed.narrow(0, offset, d).view({1, d});
                matmul_strided(probabilities, v, out);
            }
        }
        matmul_packed_simd(normalized_, layer.output, projection_);
        ops::add_out(residual_, input_, projection_);
        w.normalize(normalized_, residual_, layer.ffn_norm);
        matmul_packed_simd(normalized_, layer.up, up_);
        if (layer.gate) {
            matmul_packed_simd(normalized_, *layer.gate, activated_);
            ops::swiglu_out(activated_, activated_, up_);
        } else {
            ops::relu_out(activated_, up_);
        }
        matmul_packed_simd(activated_, layer.down, projection_);
        ops::add_out(input_, residual_, projection_);
    }
    w.normalize(normalized_, input_, w.norm);
}

Tensor DecodeContext::append(const std::int32_t* tokens, std::size_t count) {
    if (!count) throw std::invalid_argument("empty decoder input");
    if (count > static_cast<std::size_t>(weights_->capacity) - length_)
        throw std::length_error("decoder context capacity exceeded");
    for (std::size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= weights_->embedding.shape()[0])
            throw std::invalid_argument("invalid decoder token");

    for (std::size_t i = 0; i < count; ++i)
        step(tokens[i], static_cast<std::int64_t>(length_ + i));

    Tensor row({1, weights_->embedding.shape()[0]}, DataType::Float32, input_.allocator());
    matmul_packed_simd(normalized_, weights_->head, row);
    auto logits = row.view({row.shape()[1]});
    for (std::size_t i = 0; i < logits.numel(); ++i)
        if (!std::isfinite(logits.at(i))) throw std::runtime_error("nonfinite decoder logits");
    length_ += count;  // All throwing work precedes publication.
    return logits;
}

}  // namespace tinyinfer::cpu
