#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/model/mpfx.h"

namespace tinyinfer::cpu {

struct CheckedBlocks;
class PackedCheckpoint;

struct DecoderLayer {
    Tensor attention_norm, ffn_norm;
    struct QkvBias {
        Tensor query, key, value;
    };
    std::optional<QkvBias> bias;
    PackedMatMulRhs query, key, value, output, up, down;

    std::optional<PackedMatMulRhs> gate;

    DecoderLayer(PackedCheckpoint& reader, const mpfx::ModelConfig& c, std::size_t layer);
    DecoderLayer(const Graph& g,
                 const std::string& prefix,
                 std::int64_t h,
                 std::int64_t kv_width,
                 std::int64_t f,
                 bool gated,
                 WeightLayout layout,
                 std::size_t group_size,
                 const LayerPrecision& mask);
};

struct DecoderWeights {
    std::array<std::size_t, static_cast<std::size_t>(Projection::Count)>
    projection_bytes() const noexcept;
    std::shared_ptr<const CheckedBlocks> segments;
    Tensor embedding, norm;
    std::optional<Tensor> position;
    std::optional<LlamaOptions> llama;
    std::int64_t capacity;
    PackedMatMulRhs head;
    std::vector<DecoderLayer> layers;
    std::int64_t head_width, kv_width, group_size;
    float attention_scale;

    DecoderWeights(PackedCheckpoint& reader, const mpfx::ModelConfig& c);
    DecoderWeights(const Graph& g,
                   DecoderConfig config,
                   bool legacy,
                   std::optional<LlamaOptions> options = std::nullopt);
    void normalize(Tensor& out, const Tensor& x, const Tensor& scale) const;

    std::int64_t hidden_width() const {
        return embedding.shape()[1];
    }
};

} // namespace tinyinfer::cpu
