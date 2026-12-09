#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/ops/basic_ops.h"

#include <cmath>

namespace tinyinfer::cpu {
namespace {
// Unconstrained dimensions are inferred from the first weight that defines them.
constexpr std::int64_t inferred = -1;

const Tensor& parameter(const Graph& graph, const char* name, const Shape& shape) {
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

struct DecoderWeights {
    Tensor embedding, position, norm;
    const float attention_scale;
    PackedMatMulRhs query, key, value, output, up, down, head;

    explicit DecoderWeights(const Graph& g)
        : embedding(parameter(g, "embedding", {inferred, inferred})),
          position(parameter(g, "position", {inferred, hidden_width()})),
          norm(parameter(g, "norm_scale", {hidden_width()})),
          attention_scale(static_cast<float>(1.0 / std::sqrt(static_cast<double>(hidden_width())))),
          query(parameter(g, "query_weight", {hidden_width(), hidden_width()})),
          key(parameter(g, "key_weight", {hidden_width(), hidden_width()})),
          value(parameter(g, "value_weight", {hidden_width(), hidden_width()})),
          output(parameter(g, "out_weight", {hidden_width(), hidden_width()})),
          up(parameter(g, "up_weight", {hidden_width(), inferred})),
          down(parameter(g, "down_weight", {static_cast<std::int64_t>(up.columns()), hidden_width()})),
          head(parameter(g, "lm_head", {hidden_width(), embedding.shape()[0]})) {}

    std::int64_t hidden_width() const { return embedding.shape()[1]; }
};

DecoderPlan::DecoderPlan(const Graph& graph) : weights_(std::make_shared<DecoderWeights>(graph)) {}

DecodeContext DecoderPlan::create_context(std::shared_ptr<Allocator> allocator) const {
    return DecodeContext(weights_, std::move(allocator));
}

DecodeContext::DecodeContext(std::shared_ptr<const DecoderWeights> weights,
                             std::shared_ptr<Allocator> allocator)
    : weights_(std::move(weights)), keys_(weights_->position.shape(), DataType::Float32, allocator),
      values_(weights_->position.shape(), DataType::Float32, allocator),
      input_({1, weights_->hidden_width()}, DataType::Float32, allocator),
      normalized_(input_.shape(), DataType::Float32, allocator),
      projection_(input_.shape(), DataType::Float32, allocator),
      residual_(input_.shape(), DataType::Float32, allocator),
      scores_({keys_.shape()[0]}, DataType::Float32, allocator),
      probabilities_(scores_.shape(), DataType::Float32, allocator),
      up_({1, static_cast<std::int64_t>(weights_->up.columns())}, DataType::Float32, allocator),
      activated_(up_.shape(), DataType::Float32, allocator) {}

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
    ops::add_out(input_, w.embedding.narrow(0, token, 1), w.position.narrow(0, pos, 1));
    ops::layer_norm_out(normalized_, input_, w.norm);
    matmul_packed_simd(normalized_, w.query, projection_);
    auto key_row = keys_.narrow(0, pos, 1);
    auto value_row = values_.narrow(0, pos, 1);
    matmul_packed_simd(normalized_, w.key, key_row);
    matmul_packed_simd(normalized_, w.value, value_row);
    ++projected_rows_;

    // This query sees the committed prefix and its own call's staged rows through pos.
    auto keys = keys_.narrow(0, 0, pos + 1);
    keys.transpose(0, 1);
    auto scores = scores_.narrow(0, 0, pos + 1).view({1, pos + 1});
    auto probabilities = probabilities_.narrow(0, 0, pos + 1).view({1, pos + 1});
    // Read the dense KV prefix directly instead of packing both matrices per token.
    matmul_strided(projection_, keys, scores);
    for (std::size_t i = 0; i < scores.numel(); ++i) scores.at(i) *= w.attention_scale;
    ops::softmax_out(probabilities, scores);
    // Q and the first normalization are dead after attention scoring.
    matmul_strided(probabilities, values_.narrow(0, 0, pos + 1), normalized_);
    matmul_packed_simd(normalized_, w.output, projection_);
    ops::add_out(residual_, input_, projection_);
    ops::layer_norm_out(normalized_, residual_, w.norm);
    matmul_packed_simd(normalized_, w.up, up_);
    ops::relu_out(activated_, up_);
    matmul_packed_simd(activated_, w.down, projection_);
    ops::add_out(input_, residual_, projection_);
    ops::layer_norm_out(normalized_, input_, w.norm);
}

Tensor DecodeContext::append(const std::int32_t* tokens, std::size_t count) {
    if (!count) throw std::invalid_argument("empty decoder input");
    if (count > static_cast<std::size_t>(keys_.shape()[0]) - length_)
        throw std::length_error("decoder context capacity exceeded");
    for (std::size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= weights_->embedding.shape()[0])
            throw std::invalid_argument("invalid decoder token");

    for (std::size_t i = 0; i < count; ++i)
        step(tokens[i], static_cast<std::int64_t>(length_ + i));

    Tensor row({1, weights_->embedding.shape()[0]}, DataType::Float32, keys_.allocator());
    matmul_packed_simd(normalized_, weights_->head, row);
    auto logits = row.view({row.shape()[1]});
    for (std::size_t i = 0; i < logits.numel(); ++i)
        if (!std::isfinite(logits.at(i))) throw std::runtime_error("nonfinite decoder logits");
    length_ += count;  // All throwing work precedes publication.
    return logits;
}

}  // namespace tinyinfer::cpu
