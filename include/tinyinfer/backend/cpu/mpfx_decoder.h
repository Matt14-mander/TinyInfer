#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/model/mpfx.h"

namespace tinyinfer::cpu {

struct MpfxDecoder {
    mpfx::ModelConfig config;  // Original checkpoint limits and EOS.
    DecoderPlan plan;
};

// Omit capacity to use the model limit. A smaller limit reduces per-context KV.
MpfxDecoder load_mpfx_decoder(const std::string& path,
                              std::optional<std::int64_t> capacity = std::nullopt,
                              WeightLayout layout = WeightLayout::RowMajor, Int8Options int8 = {});

}  // namespace tinyinfer::cpu
