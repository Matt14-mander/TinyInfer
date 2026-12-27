#include "paged_decoder_kv.h"

#include <algorithm>
#include <climits>
#include <cstring>

namespace miniprefix {
namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;

int dimension(std::uint64_t n) {
    if (!n || n > INT_MAX) throw std::invalid_argument("invalid paged decoder dimension");
    return static_cast<int>(n);
}

DecoderKvRows allocate_rows(std::int64_t rows, std::int64_t width, const std::shared_ptr<Allocator>& alloc) {
    return {Tensor({rows,width}, DataType::Float32, alloc), Tensor({rows,width}, DataType::Float32, alloc)};
}

DecoderKvRows slice(const DecoderKvRows& source, std::int64_t first, std::int64_t count) {
    return {source.keys.narrow(0,first,count), source.values.narrow(0,first,count)};
}
} // namespace

PagedDecoderPool::PagedDecoderPool(KvCacheConfig config, DecoderKvLayout layout, int vocabulary,
                                   const std::shared_ptr<Allocator>& allocator)
    : layout_(layout), manager(config, dimension(layout.layers), dimension(layout.width),
                               dimension(layout.capacity), vocabulary) {
    if (config.prefix_cache_blocks) throw std::invalid_argument("paged decoder prefix cache unsupported");
    const auto rows = manager.reserved_bytes() / (2 * sizeof(float)) / layout.width;
    pages_ = allocate_rows(rows, layout.width, allocator);
    // Temporary bridge to contiguous attention. Shared across requests and layers.
    const auto available = std::int64_t(config.max_blocks) * config.block_tokens;
    if (std::min(layout.capacity, available) > config.block_tokens)
        scratch_ = allocate_rows(std::min(layout.capacity, available), layout.width, allocator);
}

class PagedDecoderPool::Storage final : public DecoderKvStorage {
    PagedDecoderPool& pool_;
    RequestId id_;
    std::unique_ptr<KVManager::Append> txn_;
    std::int64_t reserved_end_ = 0, end_ = 0;
    mutable std::int64_t gathered_ = 0;
    std::size_t layer_ = 0;

    std::size_t offset(std::size_t layer, std::int64_t token) const {
        return pool_.manager.offset(txn_->sequence(), static_cast<int>(layer), static_cast<int>(token));
    }

public:
    Storage(PagedDecoderPool& pool, const RequestId& id) : pool_(pool), id_(id) {
        pool_.manager.create(id_);
    }
    ~Storage() override {
        rollback();
        pool_.manager.release(id_);
    }

    DecoderKvLayout layout() const noexcept override { return pool_.layout_; }

    void begin_append(std::size_t committed, const std::int32_t* tokens, std::size_t count) override {
        auto& manager = pool_.manager;
        if (txn_ || std::size_t(manager.sequence(id_).used) != committed)
            throw std::logic_error("paged decoder length mismatch");
        // The manager snapshots real IDs and reserves all physical pages before
        // the first projection. Append's destructor rolls back on any exception.
        std::unique_ptr<KVManager::Append> pending(new KVManager::Append(
            manager.prepare_append(id_, std::vector<TokenId>(tokens, tokens+count))));
        if (pending->tail_copy()) throw std::logic_error("unexpected shared decoder tail");
        reserved_end_ = static_cast<std::int64_t>(committed + count);
        end_ = 0;
        txn_ = std::move(pending);
    }

    std::size_t write_limit(std::size_t start, std::size_t requested) const override {
        const std::size_t page = pool_.manager.config().block_tokens;
        return std::min(requested, page - start % page);
    }

    DecoderKvRows writable(std::size_t layer, std::int64_t start, std::int64_t count) override {
        if (!txn_ || layer >= layout().layers || start < txn_->sequence().used || count <= 0 ||
            start > reserved_end_ - count || write_limit(start,count) != std::size_t(count))
            throw std::logic_error("invalid paged projection");
        layer_ = layer;
        end_ = start + count;
        gathered_ = 0;
        return slice(pool_.pages_, offset(layer,start)/layout().width, count);
    }

    DecoderKvRows prefix(std::size_t layer, std::int64_t visible) const override {
        if (!txn_ || layer != layer_ || visible <= 0 || visible > end_)
            throw std::logic_error("invalid paged prefix");
        const auto page = pool_.manager.config().block_tokens;
        const auto width = layout().width;
        if (visible <= page) return slice(pool_.pages_, offset(layer,0)/width, visible);
        // Gather each visible row once per layer/chunk, after in-place RoPE.
        while (gathered_ < visible) {
            const auto n = std::min(visible-gathered_, page-gathered_%page);
            const auto from = offset(layer,gathered_);
            const auto to = gathered_*width;
            const auto bytes = n*width*sizeof(float);
            std::memcpy(pool_.scratch_.keys.data_f32()+to, pool_.pages_.keys.data_f32()+from, bytes);
            std::memcpy(pool_.scratch_.values.data_f32()+to, pool_.pages_.values.data_f32()+from, bytes);
            gathered_ += n;
        }
        return slice(pool_.scratch_, 0, visible);
    }

    void commit() noexcept override {
        // prepare_append reserved token capacity; no shared tails are accepted.
        txn_->commit();
        txn_.reset();
    }
    void rollback() noexcept override { txn_.reset(); }
    void reset() noexcept override { pool_.manager.reset_sequence(id_); }
};

std::unique_ptr<DecoderKvStorage> PagedDecoderPool::create(const RequestId& id) {
    return std::make_unique<Storage>(*this,id);
}

} // namespace miniprefix
