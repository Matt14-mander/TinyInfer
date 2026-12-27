#pragma once

#include "model.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

namespace miniprefix {

// Supply an immutable, preinterleaved A8 plan and a scheduler calibrated
// once for the shared pool. Each request gets its own dense KV and scratch.
std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler);

} // namespace miniprefix
