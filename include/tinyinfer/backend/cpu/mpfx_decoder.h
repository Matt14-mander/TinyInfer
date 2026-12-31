#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "tinyinfer/model/mpfx.h"

namespace tinyinfer::cpu {

struct MpfxDecoder {
    mpfx::ModelConfig config; // Original checkpoint limits and EOS.
    DecoderPlan plan;
};

// Auto-detect MPFX0001/MPFX0002 (FP32) or packed MPFQ0001/MPFQ0002/MPFQ0003 checkpoints.
MpfxDecoder load_mpfx_decoder(const std::string& path,
                              std::optional<std::int64_t> capacity = std::nullopt);
// Explicit packing applies only to FP32 source files.
MpfxDecoder load_mpfx_decoder(const std::string& path,
                              std::optional<std::int64_t> capacity,
                              WeightLayout layout,
                              Int8Options int8 = {},
                              Int4Overrides int4 = {});

// Convert once. Refuses to replace an existing checkpoint.
void export_int8_mpfx(const std::string& source,
                      const std::string& destination,
                      Int8Options options = {});

// A selection file is only needed for conversion or the online reference.
struct Int4Plan {
    Int8Options quantization{};
    Int4Overrides overrides{};
};
Int4Plan read_int4_plan(const std::string& path);
void export_int4_mpfx(const std::string& source,
                      const std::string& destination,
                      Int4Plan plan = {});

// MPFQ0003 only. Keep the backing file immutable while plans or contexts exist.
MpfxDecoder map_mpfx_decoder(const std::string& path,
                             std::optional<std::int64_t> capacity = std::nullopt);
void export_mapped_mpfx(const std::string& source,
                        const std::string& destination,
                        Int4Plan plan = {});

// MPFQ0004. Eager validates everything before returning. Deferred policies
// validate each segment once before use. Keep the file immutable throughout.
// AsyncFixed keeps two groups ahead. AsyncAdaptive adjusts between one and six.
// AsyncCost uses smoothed per-layer check and compute times (two to six groups).
enum class WeightLoading { Eager, OnDemand, Prefetch, AsyncFixed, AsyncAdaptive, AsyncCost };
MpfxDecoder map_segmented_mpfx(const std::string& path,
                               std::optional<std::int64_t> capacity,
                               WeightLoading policy = WeightLoading::Eager);
void export_segmented_mpfx(const std::string& source,
                           const std::string& destination,
                           Int4Plan plan = {});

} // namespace tinyinfer::cpu
