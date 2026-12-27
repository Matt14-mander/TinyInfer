#pragma once

#include "miniprefix/kv_manager.h"
#include "tinyinfer/backend/cpu/decoder_kv.h"

namespace miniprefix {

// One pool per serial runner, outliving all its contexts. KVManager owns the
// page tables and reservations. Only the backend knows about CPU payloads.
class PagedDecoderPool {
    class Storage;
    tinyinfer::cpu::DecoderKvLayout layout_;
    tinyinfer::cpu::DecoderKvRows pages_, scratch_;

public:
    KVManager manager;
    PagedDecoderPool(KvCacheConfig config, tinyinfer::cpu::DecoderKvLayout layout, int vocabulary,
                     const std::shared_ptr<tinyinfer::Allocator>& allocator);
    std::unique_ptr<tinyinfer::cpu::DecoderKvStorage> create(const RequestId& id);
};

} // namespace miniprefix
