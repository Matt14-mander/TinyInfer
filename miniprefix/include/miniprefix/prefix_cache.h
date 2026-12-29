#pragma once
#include "paged_kv.h"
#include <memory>

namespace miniprefix {
// Exact page-token trie with variable-length final edges. Paths encode the
// entire causal history; no hashes or
// cross-runner keys. Structural ancestors may survive eviction without a KV lease.
class ExactPrefixCache {
    int lookup(PagedSequence&, const std::vector<std::int32_t>&, bool touch, bool retain);
    struct Index;
    KvBlockPool& pool_;
    std::unique_ptr<Index> index_;
    std::size_t hits_ = 0, misses_ = 0, reused_ = 0, evictions_ = 0;

public:
    explicit ExactPrefixCache(KvBlockPool& pool);
    ExactPrefixCache(const ExactPrefixCache&) = delete;
    ExactPrefixCache& operator=(const ExactPrefixCache&) = delete;
    ~ExactPrefixCache();
    std::size_t size() const;
    std::size_t index_nodes() const;
    std::size_t key_token_bytes() const;
    std::size_t hits() const;
    std::size_t misses() const;
    std::size_t reused_tokens() const;
    std::size_t evictions() const;
    std::size_t cache_only_blocks() const;
    void clear() noexcept;
    // Reuse the longest cached token prefix, keeping one prompt token for logits.
    int reuse(PagedSequence& sequence, const std::vector<std::int32_t>& prompt);
    // Probe has no reference, LRU or statistics side effects. It is not a guarantee.
    std::size_t probe(const std::vector<std::int32_t>& prompt);
    // Non-owning lookup used only within a synchronous plan.
    PagedSequence preview(const std::vector<std::int32_t>& prompt);
    // Number of consecutive exact, live full edges. A longer or shorter
    // partial match does not prove publication will only touch existing keys.
    std::size_t cached_full_pages(const std::vector<std::int32_t>& history) const;
    // Acquire references into an empty sequence without touching LRU/statistics.
    // Caller releases with the same pool; the pool must outlive the lease.
    int acquire(PagedSequence& lease, const std::vector<std::int32_t>& prompt);
    // Account the actually restored snapshot; touch only still-indexed matching pages.
    void record_reuse(const PagedSequence& sequence,
                      const std::vector<std::int32_t>& prompt) noexcept;
    void publish(const PagedSequence& sequence);
    // Drop one LRU cache reference, not necessarily a physical page: active
    // sequence references survive. False means no cache entry was available.
    bool evict_one();
    // One physical ID per cache reference, oldest first; no touch or retain.
    std::vector<int> eviction_candidates() const;
};
} // namespace miniprefix
