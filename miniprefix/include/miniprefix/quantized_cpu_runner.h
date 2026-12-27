#pragma once

#include "model.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

namespace miniprefix {

struct DenseKvConfig {
    // Only the resident and promised K/V payload counts against this limit.
    std::size_t budget_bytes = SIZE_MAX;
    std::shared_ptr<tinyinfer::Allocator> allocator = tinyinfer::default_allocator();
};

// Supply an immutable, preinterleaved A8 plan and a scheduler calibrated
// once for the shared pool. Each request gets its own dense KV and scratch.
std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler);
std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler, DenseKvConfig dense);

} // namespace miniprefix
