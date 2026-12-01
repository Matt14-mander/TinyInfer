#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/ops/basic_ops.h"

#include <cmath>

namespace tinyinfer::cpu {
namespace {
const Tensor& parameter(const Graph& graph, const char* name, const Shape& shape) {
    for (const auto& v : graph.values()) {
        if (v.name == name && graph.is_constant(v.id) && v.spec.shape == shape &&
            v.spec.dtype == DataType::Float32)
            return graph.constant(v.id);
    }
    throw std::invalid_argument(std::string("missing or incompatible decoder parameter: ") + name);
}

Tensor project(const Tensor& row, const PackedMatMulRhs& weight) {
    Tensor out({1, static_cast<std::int64_t>(weight.columns())});
    matmul_packed_simd(row, weight, out);
    return out;
}
}  // namespace

struct DecoderWeights {
    Tensor embedding, position, norm;
    PackedMatMulRhs query, key, value, output, up, down, head;

    explicit DecoderWeights(const Graph& g)
        : embedding(parameter(g, "embedding", {5,4})), position(parameter(g, "position", {3,4})),
          norm(parameter(g, "norm_scale", {4})), query(parameter(g, "query_weight", {4,4})),
          key(parameter(g, "key_weight", {4,4})), value(parameter(g, "value_weight", {4,4})),
          output(parameter(g, "out_weight", {4,4})), up(parameter(g, "up_weight", {4,8})),
          down(parameter(g, "down_weight", {8,4})), head(parameter(g, "lm_head", {4,5})) {}
};

DecoderPlan::DecoderPlan(const Graph& graph) : weights_(std::make_shared<DecoderWeights>(graph)) {}

DecodeContext DecoderPlan::create_context(std::shared_ptr<Allocator> allocator) const {
    return DecodeContext(weights_, std::move(allocator));
}

DecodeContext::DecodeContext(std::shared_ptr<const DecoderWeights> weights,
                             std::shared_ptr<Allocator> allocator)
    : weights_(std::move(weights)), keys_(weights_->position.shape(), DataType::Float32, allocator),
      values_(weights_->position.shape(), DataType::Float32, allocator) {}

Tensor DecodeContext::prefill(const std::vector<std::int32_t>& tokens) {
    if (length_) throw std::logic_error("prefill requires an empty context");
    return append(tokens.data(), tokens.size());
}

Tensor DecodeContext::decode(std::int32_t token) {
    if (!length_) throw std::logic_error("decode requires a committed prefix");
    return append(&token, 1);
}

Tensor DecodeContext::step(std::int32_t token, std::int64_t pos) {
    const auto& w = *weights_;
    const auto x = ops::add(w.embedding.narrow(0, token, 1), w.position.narrow(0, pos, 1));
    auto norm = ops::layer_norm(x, w.norm);
    const auto query = project(norm, w.query);
    auto key_row = keys_.narrow(0, pos, 1);
    auto value_row = values_.narrow(0, pos, 1);
    matmul_packed_simd(norm, w.key, key_row);
    matmul_packed_simd(norm, w.value, value_row);
    ++projected_rows_;

    // This query sees the committed prefix and its own call's staged rows through pos.
    auto keys = keys_.narrow(0, 0, pos + 1);
    keys.transpose(0, 1);
    auto scores = ops::matmul(query, keys);
    for (std::size_t i = 0; i < scores.numel(); ++i) scores.at(i) *= 0.5F;
    const auto mixed = ops::matmul(ops::softmax(scores), values_.narrow(0, 0, pos + 1));
    const auto residual = ops::add(x, project(mixed, w.output));
    norm = ops::layer_norm(residual, w.norm);
    const auto block = ops::add(residual, project(ops::relu(project(norm, w.up)), w.down));
    return ops::layer_norm(block, w.norm);
}

Tensor DecodeContext::append(const std::int32_t* tokens, std::size_t count) {
    if (!count) throw std::invalid_argument("empty decoder input");
    if (count > static_cast<std::size_t>(keys_.shape()[0]) - length_)
        throw std::length_error("decoder context capacity exceeded");
    for (std::size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= weights_->embedding.shape()[0])
            throw std::invalid_argument("invalid decoder token");

    Tensor hidden;
    for (std::size_t i = 0; i < count; ++i)
        hidden = step(tokens[i], static_cast<std::int64_t>(length_ + i));

    Tensor row({1, weights_->embedding.shape()[0]}, DataType::Float32, keys_.allocator());
    matmul_packed_simd(hidden, weights_->head, row);
    auto logits = row.view({row.shape()[1]});
    for (std::size_t i = 0; i < logits.numel(); ++i)
        if (!std::isfinite(logits.at(i))) throw std::runtime_error("nonfinite decoder logits");
    length_ += count;  // All throwing work precedes publication.
    return logits;
}

}  // namespace tinyinfer::cpu
