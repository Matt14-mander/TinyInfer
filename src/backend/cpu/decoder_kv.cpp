#include "tinyinfer/backend/cpu/decoder_kv.h"

#include <limits>

namespace tinyinfer::cpu {

std::size_t DecoderKvLayout::dense_bytes() const {
    if (!layers || capacity <= 0 || width <= 0)
        throw std::invalid_argument("invalid decoder KV layout");
    std::size_t bytes = 2 * sizeof(float);
    for (auto factor : {std::uint64_t(capacity), std::uint64_t(width), std::uint64_t(layers)}) {
        if (factor > std::numeric_limits<std::size_t>::max() / bytes)
            throw std::overflow_error("dense KV payload size overflow");
        bytes *= static_cast<std::size_t>(factor);
    }
    return bytes;
}

namespace {
class DenseDecoderKv final : public DecoderKvStorage {
public:
    DenseDecoderKv(DecoderKvLayout layout, const std::shared_ptr<Allocator>& allocator)
        : layout_(layout) {
        layout.dense_bytes();
        const Shape shape{layout.capacity, layout.width};
        layers_.reserve(layout.layers);
        for (std::size_t i = 0; i < layout.layers; ++i)
            layers_.push_back({Tensor(shape, DataType::Float32, allocator),
                               Tensor(shape, DataType::Float32, allocator)});
    }

    DecoderKvLayout layout() const noexcept override {
        return layout_;
    }

    DecoderKvRows writable(std::size_t layer, std::int64_t start, std::int64_t count) override {
        const auto& kv = layers_.at(layer);
        return {kv.keys.narrow(0, start, count), kv.values.narrow(0, start, count)};
    }

    bool stable_attention_data() const noexcept override {
        return true;
    }

    DecoderKvRows prefix(std::size_t layer, std::int64_t visible) const override {
        const auto& kv = layers_.at(layer);
        return {kv.keys.narrow(0, 0, visible), kv.values.narrow(0, 0, visible)};
    }

    // Fixed storage needs no reservation or copying. DecodeContext never
    // exposes discarded rows until each layer has overwritten them.
    void begin_append(std::size_t, const std::int32_t*, std::size_t) override {}
    void commit() noexcept override {}
    void rollback() noexcept override {}
    void reset() noexcept override {}

private:
    DecoderKvLayout layout_;
    std::vector<DecoderKvRows> layers_;
};
} // namespace

std::unique_ptr<DecoderKvStorage> make_dense_decoder_kv(DecoderKvLayout layout,
                                                        std::shared_ptr<Allocator> allocator) {
    return std::make_unique<DenseDecoderKv>(layout, allocator);
}

} // namespace tinyinfer::cpu
