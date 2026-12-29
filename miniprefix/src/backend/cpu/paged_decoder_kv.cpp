#include "paged_decoder_kv.h"

#include <algorithm>
#include <climits>
#include <cstring>

namespace miniprefix {
namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;

int dimension(std::uint64_t n) {
    if (!n || n > INT_MAX)
        throw std::invalid_argument("invalid paged decoder dimension");
    return static_cast<int>(n);
}

DecoderKvRows
allocate_rows(std::int64_t rows, std::int64_t width, const std::shared_ptr<Allocator>& alloc) {
    return {Tensor({rows, width}, DataType::Float32, alloc),
            Tensor({rows, width}, DataType::Float32, alloc)};
}

DecoderKvRows slice(const DecoderKvRows& source, std::int64_t first, std::int64_t count) {
    return {source.keys.narrow(0, first, count), source.values.narrow(0, first, count)};
}
} // namespace

PagedDecoderPool::PagedDecoderPool(KvCacheConfig config,
                                   DecoderKvLayout layout,
                                   int vocabulary,
                                   const std::shared_ptr<Allocator>& allocator,
                                   PagedAttentionMode mode)
    : layout_(layout), manager(config,
                               dimension(layout.layers),
                               dimension(layout.width),
                               dimension(layout.capacity),
                               vocabulary) {
    const auto rows = manager.reserved_bytes() / (2 * sizeof(float)) / layout.width;
    pages_ = allocate_rows(rows, layout.width, allocator);
    if (mode == PagedAttentionMode::Segmented) {
        spans_.resize(std::min(manager.max_sequence_blocks(), std::size_t(config.max_blocks)));
        return;
    }
    // Retain the P11.4.2 gather path only for paired benchmark comparisons.
    const auto available = std::int64_t(config.max_blocks) * config.block_tokens;
    if (std::min(layout.capacity, available) > config.block_tokens)
        scratch_ = allocate_rows(std::min(layout.capacity, available), layout.width, allocator);
}

CostStats PagedDecoderPool::cost_stats() const {
    auto result = manager.cost_stats();
    result.cow_pages = costs_.cow_pages;
    result.cow_bytes = costs_.cow_bytes;
    result.cow_copy_ns = costs_.cow_copy_ns;
    result.cow_timed_copies = costs_.cow_timed_copies;
    return result;
}

class PagedDecoderPool::Storage final : public DecoderKvStorage {
    PagedDecoderPool& pool_;
    RequestId id_;
    std::unique_ptr<KVManager::Append> txn_;
    std::int64_t reserved_end_ = 0, end_ = 0;
    mutable std::int64_t gathered_ = 0;
    std::size_t layer_ = 0;

    std::size_t offset(std::size_t layer, std::int64_t token) const {
        return pool_.manager.offset(
            txn_->sequence(), static_cast<int>(layer), static_cast<int>(token));
    }

public:
    Storage(PagedDecoderPool& pool, const RequestId& id) : pool_(pool), id_(id) {
        pool_.manager.create(id_);
    }
    ~Storage() override {
        rollback();
        pool_.manager.release(id_);
    }

    DecoderKvLayout layout() const noexcept override {
        return pool_.layout_;
    }

    std::size_t restored_rows() const override {
        if (txn_)
            throw std::logic_error("cannot restore staged KV");
        return pool_.manager.sequence(id_).used;
    }

    void
    begin_append(std::size_t committed, const std::int32_t* tokens, std::size_t count) override {
        auto& manager = pool_.manager;
        if (txn_ || std::size_t(manager.sequence(id_).used) != committed)
            throw std::logic_error("paged decoder length mismatch");
        // The manager snapshots real IDs and reserves all physical pages before
        // the first projection. Append's destructor rolls back on any exception.
        std::unique_ptr<KVManager::Append> pending;
        if (!pool_.prepared.empty()) {
            const auto& next = *pool_.prepared.back();
            if (&next.sequence() != &manager.sequence(id_) || next.tokens().size() != count ||
                !std::equal(next.tokens().begin(), next.tokens().end(), tokens))
                throw std::logic_error("out of order batch transaction");
            pending = std::move(pool_.prepared.back());
            pool_.prepared.pop_back();
        } else {
            pending.reset(new KVManager::Append(
                manager.prepare_append(id_, std::vector<TokenId>(tokens, tokens + count))));
        }
        if (pending->tail_copy()) {
            // The old lease stays pinned until commit. Copy only the valid rows
            // (including already rotated keys) before exposing the private page.
            auto& costs = pool_.costs_;
            CostTimer timer(pool_.timing_, costs.cow_copy_ns);
            pending->copy_shared_tail([&](std::size_t dst, std::size_t src, std::size_t n) {
                auto* k = pool_.pages_.keys.data_f32();
                auto* v = pool_.pages_.values.data_f32();
                std::memcpy(k + dst, k + src, n * sizeof(float));
                std::memcpy(v + dst, v + src, n * sizeof(float));
                costs.cow_bytes += 2 * n * sizeof(float);
            });
            ++costs.cow_pages;
            if (pool_.timing_)
                ++costs.cow_timed_copies;
        }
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
            start > reserved_end_ - count || write_limit(start, count) != std::size_t(count))
            throw std::logic_error("invalid paged projection");
        layer_ = layer;
        end_ = start + count;
        gathered_ = 0;
        return slice(pool_.pages_, offset(layer, start) / layout().width, count);
    }

    // Only the descriptor array is shared in segmented mode. Gather also
    // reuses the actual K/V buffer and must consume each row synchronously.
    bool stable_attention_data() const noexcept override {
        return !pool_.spans_.empty();
    }

    DecoderKvSegments segments(std::size_t layer, std::int64_t end) const override {
        if (pool_.spans_.empty())
            return {};
        if (!txn_ || layer != layer_ || end <= 0 || end != end_)
            throw std::logic_error("invalid paged segment range");
        const std::int64_t page = pool_.manager.config().block_tokens;
        std::size_t n = 0;
        for (std::int64_t start = 0; start < end; start += page) {
            const auto from = offset(layer, start);
            pool_.spans_.at(n++) = {pool_.pages_.keys.data_f32() + from,
                                    pool_.pages_.values.data_f32() + from,
                                    std::min(page, end - start)};
        }
        return {pool_.spans_.data(), n};
    }

    DecoderKvRows prefix(std::size_t layer, std::int64_t visible) const override {
        if (!pool_.spans_.empty())
            throw std::logic_error("segmented KV has no dense prefix");
        if (!txn_ || layer != layer_ || visible <= 0 || visible > end_)
            throw std::logic_error("invalid paged prefix");
        const auto page = pool_.manager.config().block_tokens;
        const auto width = layout().width;
        if (visible <= page)
            return slice(pool_.pages_, offset(layer, 0) / width, visible);
        // Gather each visible row once per layer/chunk, after in-place RoPE.
        while (gathered_ < visible) {
            const auto n = std::min(visible - gathered_, page - gathered_ % page);
            const auto from = offset(layer, gathered_);
            const auto to = gathered_ * width;
            const auto bytes = n * width * sizeof(float);
            std::memcpy(
                pool_.scratch_.keys.data_f32() + to, pool_.pages_.keys.data_f32() + from, bytes);
            std::memcpy(pool_.scratch_.values.data_f32() + to,
                        pool_.pages_.values.data_f32() + from,
                        bytes);
            gathered_ += n;
        }
        return slice(pool_.scratch_, 0, visible);
    }

    void commit() noexcept override {
        // Token capacity and any required private tail are ready before projection.
        txn_->commit();
        txn_.reset();
    }
    void rollback() noexcept override {
        txn_.reset();
    }
    void reset() noexcept override {
        pool_.manager.reset_sequence(id_);
    }
};

std::unique_ptr<DecoderKvStorage> PagedDecoderPool::create(const RequestId& id) {
    return std::make_unique<Storage>(*this, id);
}

} // namespace miniprefix
