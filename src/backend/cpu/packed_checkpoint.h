#pragma once

#include "tinyinfer/backend/cpu/mpfx_decoder.h"
#include <fstream>

namespace tinyinfer::cpu {

// Single-pass MPFQ reader. The validated header determines all tensor shapes.
class PackedCheckpoint {
public:
    explicit PackedCheckpoint(std::ifstream&& after_magic, std::optional<std::int64_t> capacity,
                              bool k4);
    MpfxDecoder load();
    Tensor tensor(const Shape& shape);
    PackedMatMulRhs matrix(std::size_t k, std::size_t n, Projection kind, std::size_t layer = 0);

    mpfx::ModelConfig config;
    LlamaOptions options;
private:
    void read(void* dst, std::size_t bytes);
    void finish();
    std::ifstream file_;
    std::uint64_t hash_ = 14695981039346656037ULL;
};

}  // namespace tinyinfer::cpu
