#include "miniprefix/model.h"

namespace miniprefix {
std::optional<std::vector<GenerationResult>>
ModelRunner::append_generation_batch(const std::vector<BatchInput>& inputs, bool) {
    // Avoid allocating the wrapper after KV publication.
    std::vector<GenerationResult> result;
    result.reserve(inputs.size());
    auto rows = append_batch(inputs);
    if (!rows)
        return std::nullopt;
    for (auto& row : *rows)
        result.emplace_back(std::move(row));
    return result;
}
void RunnerStats::update_kv_stats(const KvStats& stats) {
    live_sequences = stats.live_sequences;
    live_kv_bytes = stats.live_kv_bytes;
    peak_kv_bytes = stats.peak_kv_bytes;
    forward_tokens = stats.forward_tokens;
    kv_block_tokens = stats.kv_block_tokens;
    kv_total_blocks = stats.kv_total_blocks;
    kv_live_blocks = stats.kv_live_blocks;
    kv_peak_blocks = stats.kv_peak_blocks;
    kv_reserved_bytes = stats.kv_reserved_bytes;
    prefix_cache_capacity = stats.prefix_cache_capacity;
    kv_cached_blocks = stats.kv_cached_blocks;
    kv_cache_only_blocks = stats.kv_cache_only_blocks;
    prefix_hits = stats.prefix_hits;
    prefix_misses = stats.prefix_misses;
    prefix_reused_tokens = stats.prefix_reused_tokens;
    prefix_evictions = stats.prefix_evictions;
}
} // namespace miniprefix
