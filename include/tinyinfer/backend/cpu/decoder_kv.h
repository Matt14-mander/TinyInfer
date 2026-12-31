#pragma once

#include "tinyinfer/core/tensor.h"

namespace tinyinfer::cpu {

struct DecoderKvLayout {
    std::size_t layers;
    std::int64_t capacity;
    std::int64_t width; // kv_heads * head_width, FP32 per row
    std::size_t dense_bytes() const;
};

struct DecoderKvRows {
    Tensor keys, values;
};

// Borrowed FP32 rows in logical order. Each span is packed [rows, layout.width].
// Valid through attention for the current layer/chunk, until the next KV write.
struct DecoderKvSegment {
    const float* keys;
    const float* values;
    std::int64_t rows;
};

struct DecoderKvSegments {
    const DecoderKvSegment* data = nullptr;
    std::size_t count = 0;
};

// One empty store per synchronous DecodeContext. The context owns the
// committed length. begin_append must leave the store unchanged on failure.
// After success exactly one commit or rollback covers all chunks and layers.
class DecoderKvStorage {
public:
    virtual ~DecoderKvStorage() = default;
    virtual DecoderKvLayout layout() const noexcept = 0;
    // Token IDs are borrowed for this call only. The storage may snapshot them.
    virtual void
    begin_append(std::size_t committed, const std::int32_t* tokens, std::size_t count) = 0;
    // Return a positive contiguous write length no greater than requested.
    virtual std::size_t write_limit(std::size_t, std::size_t requested) const {
        return requested;
    }
    // Aliasing [count, width] outputs for new rows only. Writes (including
    // in-place RoPE) must be visible to subsequent reads in this transaction.
    virtual DecoderKvRows writable(std::size_t layer, std::int64_t start, std::int64_t count) = 0;
    // Opt in only if copied segment pointers (or contiguous prefix data)
    // remain readable across other requests' writes until this layer ends.
    // The descriptor array itself may still be shared scratch.
    virtual bool stable_attention_data() const noexcept {
        return false;
    }
    // Optional direct access to [0, end) after projection/RoPE. Empty selects
    // prefix() instead. The decoder masks future rows for each query.
    virtual DecoderKvSegments segments(std::size_t, std::int64_t) const {
        return {};
    }
    // Read-only contiguous fallback covering exactly [0, visible).
    virtual DecoderKvRows prefix(std::size_t layer, std::int64_t visible) const = 0;
    virtual void commit() noexcept = 0;
    virtual void rollback() noexcept = 0;
    // Only stores supporting external prefix restoration expose committed rows.
    virtual std::size_t restored_rows() const {
        return 0;
    }
    virtual void reset() noexcept = 0;
};

std::unique_ptr<DecoderKvStorage>
make_dense_decoder_kv(DecoderKvLayout layout,
                      std::shared_ptr<Allocator> allocator = default_allocator());

} // namespace tinyinfer::cpu
