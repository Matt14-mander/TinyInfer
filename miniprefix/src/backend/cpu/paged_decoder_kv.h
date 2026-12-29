#pragma once

#include "miniprefix/kv_manager.h"
#include "tinyinfer/backend/cpu/decoder_kv.h"

namespace miniprefix {

enum class PagedAttentionMode { Segmented, Gather };

// One pool per serial runner, outliving all its contexts. KVManager owns the
// page tables and reservations. Only the backend knows about CPU payloads.
class PagedDecoderPool {
    class Storage;
    CostStats costs_;
    bool timing_ = false;
    std::vector<tinyinfer::cpu::DecoderKvSegment> spans_;
    tinyinfer::cpu::DecoderKvLayout layout_;
    tinyinfer::cpu::DecoderKvRows pages_, scratch_;

public:
    KVManager manager;
    // Prepared in reverse input order so each row can take ownership with
    // pop_back. Unclaimed transactions must die before the manager.
    std::vector<std::unique_ptr<KVManager::Append>> prepared;
    CostStats cost_stats() const;
    void set_cost_timing(bool enabled) {
        timing_ = enabled;
        manager.set_cost_timing(enabled);
    }
    PagedDecoderPool(KvCacheConfig config,
                     tinyinfer::cpu::DecoderKvLayout layout,
                     int vocabulary,
                     const std::shared_ptr<tinyinfer::Allocator>& allocator,
                     PagedAttentionMode mode = PagedAttentionMode::Segmented);
    std::size_t segment_bytes() const noexcept {
        return spans_.capacity() * sizeof(tinyinfer::cpu::DecoderKvSegment);
    }
    std::unique_ptr<tinyinfer::cpu::DecoderKvStorage> create(const RequestId& id);
};

} // namespace miniprefix
