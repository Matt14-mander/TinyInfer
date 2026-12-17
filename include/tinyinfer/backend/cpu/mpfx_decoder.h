#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/model/mpfx.h"

namespace tinyinfer::cpu {

struct MpfxDecoder {
    mpfx::ModelConfig config;  // Original checkpoint limits and EOS.
    DecoderPlan plan;
};

// Auto-detect MPFX0001 (FP32) or MPFQ0001 (already packed).
MpfxDecoder load_mpfx_decoder(const std::string& path,
                              std::optional<std::int64_t> capacity = std::nullopt);
// Explicit packing applies only to FP32 source files.
MpfxDecoder load_mpfx_decoder(const std::string& path, std::optional<std::int64_t> capacity,
                              WeightLayout layout, Int8Options int8 = {}, Int4Overrides int4 = {});

// Convert once. Refuses to replace an existing checkpoint.
void export_int8_mpfx(const std::string& source, const std::string& destination,
                      Int8Options options = {});

}  // namespace tinyinfer::cpu
