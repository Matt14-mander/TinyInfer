#pragma once

#include "model.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

namespace miniprefix {

struct DenseKvConfig {
    // Only the resident and promised K/V payload counts against this limit.
    std::size_t budget_bytes = SIZE_MAX;
    std::shared_ptr<tinyinfer::Allocator> allocator = tinyinfer::default_allocator();
};

// Paired controls for both factories. Disable optimize_prefill for P11.7.3.1
// and additionally disable parallel_prefill for P11.7.2 serial Attention.
// Supply an immutable, preinterleaved A8 plan and a scheduler calibrated
// once for the shared pool. Each request gets its own dense KV and scratch.
std::unique_ptr<ModelRunner>
make_quantized_cpu_runner(tinyinfer::cpu::MpfxDecoder model,
                          std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler);
std::unique_ptr<ModelRunner> make_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler,
    DenseKvConfig dense,
    std::shared_ptr<tinyinfer::cpu::DecodeBatchProfile> profile = {},
    std::shared_ptr<tinyinfer::cpu::DecodeProfile> single = {},
    bool parallel_prefill = tinyinfer::cpu::default_prefill_policy.parallel_attention,
    bool optimize_prefill = tinyinfer::cpu::default_prefill_policy.optimize_operators,
    tinyinfer::cpu::PrefillDispatch dispatch = tinyinfer::cpu::default_prefill_policy.dispatch);

// Paged KV uses a shared physical pool. Set prefix_cache_blocks to enable exact prefix reuse.
// Optional diagnostics contain the most recent successful multi-request Decode or Prefill.
// Read only between synchronous calls. The separate single-row profile follows the same success
// rule.
std::unique_ptr<ModelRunner> make_paged_quantized_cpu_runner(
    tinyinfer::cpu::MpfxDecoder model,
    std::shared_ptr<const tinyinfer::cpu::ProjectionScheduler> scheduler,
    KvCacheConfig pages,
    std::shared_ptr<tinyinfer::Allocator> allocator = tinyinfer::default_allocator(),
    std::shared_ptr<tinyinfer::cpu::DecodeBatchProfile> profile = {},
    std::shared_ptr<tinyinfer::cpu::DecodeProfile> single = {},
    bool parallel_prefill = tinyinfer::cpu::default_prefill_policy.parallel_attention,
    bool optimize_prefill = tinyinfer::cpu::default_prefill_policy.optimize_operators,
    tinyinfer::cpu::W8A8Tile ffn_tile = tinyinfer::cpu::default_prefill_policy.ffn_tile,
    tinyinfer::cpu::PrefillDispatch dispatch = tinyinfer::cpu::default_prefill_policy.dispatch);

} // namespace miniprefix
