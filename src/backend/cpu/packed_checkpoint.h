#pragma once

#include "tinyinfer/backend/cpu/mpfx_decoder.h"
#include <fstream>
#include <mutex>

namespace tinyinfer::cpu {

enum class BlockType { Float, Scale, Int4, Int8 };

class LayerWarmup;

struct CheckedBlocks {
    static constexpr std::size_t rows = 32;
    struct Block {
        const unsigned char* data;
        std::size_t size;
        BlockType type;
        std::uint64_t checksum = 0;
    };
    std::vector<Block> blocks;
    // First entry points at final norm and head, subsequent entries at layers.
    std::vector<std::size_t> boundaries;
    std::unique_ptr<std::once_flag[]> flags;
    void check(std::size_t index) const;
    // True only for the first context consuming a cost-sampled layer.
    bool group(std::size_t index) const;
    void computed(std::size_t index, std::uint64_t ns) const;
    void start(std::shared_ptr<const unsigned char> mapping, WeightLoading policy);
    WarmupStats stats() const;
    // Last member: join workers before destroying flags, descriptors or mapping.
    std::shared_ptr<LayerWarmup> warmup;
};

void prefetch_weights(const unsigned char* begin, std::size_t bytes);

// Single-pass MPFQ reader. The validated header determines all tensor shapes.
class PackedCheckpoint {
public:
    explicit PackedCheckpoint(std::ifstream&& after_magic,
                              std::optional<std::int64_t> capacity,
                              bool k4,
                              bool aligned);
    explicit PackedCheckpoint(const std::string& path,
                              std::optional<std::int64_t> capacity,
                              std::optional<WeightLoading> policy = std::nullopt);
    MpfxDecoder load();
    Tensor tensor(const Shape& shape);
    PackedMatMulRhs matrix(std::size_t k, std::size_t n, Projection kind, std::size_t layer = 0);

    mpfx::ModelConfig config;
    LlamaOptions options;
    std::shared_ptr<CheckedBlocks> segments;

private:
    void read(void* dst, std::size_t bytes);
    const unsigned char* view(std::size_t bytes, BlockType type);
    WeightLoading policy_ = WeightLoading::Eager;
    void header(std::optional<std::int64_t> capacity, bool k4);
    void padding(std::size_t bytes);
    const unsigned char* take(std::size_t bytes);
    void finish();
    bool aligned_ = false;
    std::shared_ptr<const unsigned char> mapping_;
    std::size_t size_ = 0, offset_ = 0;
    std::ifstream file_;
    std::uint64_t hash_ = 14695981039346656037ULL;
};

} // namespace tinyinfer::cpu
