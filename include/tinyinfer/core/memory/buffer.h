#pragma once

#include <cstddef>
#include <memory>

#include "tinyinfer/core/memory/allocator.h"

namespace tinyinfer {

inline constexpr std::size_t kDefaultBufferAlignment = alignof(std::max_align_t);

class Buffer final {
public:
    explicit Buffer(std::size_t size_bytes,
                    std::shared_ptr<Allocator> allocator = default_allocator(),
                    std::size_t alignment = kDefaultBufferAlignment);
    // Aliasing owner keeps external, immutable bytes alive across storage views.
    Buffer(std::shared_ptr<const void> view, std::size_t bytes, std::size_t alignment);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&&) = delete;
    Buffer& operator=(Buffer&&) = delete;

    void* data();
    bool read_only() const noexcept {
        return bool(view_);
    }
    const void* data() const noexcept {
        return view_ ? view_.get() : data_;
    }
    std::size_t size_bytes() const noexcept {
        return size_bytes_;
    }
    std::size_t alignment() const noexcept {
        return alignment_;
    }
    const std::shared_ptr<Allocator>& allocator() const noexcept {
        return allocator_;
    }

private:
    std::size_t size_bytes_{};
    std::size_t alignment_{};
    std::shared_ptr<Allocator> allocator_;
    std::shared_ptr<const void> view_;
    void* data_{};
};

} // namespace tinyinfer
