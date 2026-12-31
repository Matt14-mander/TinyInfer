#include "tinyinfer/core/memory/buffer.h"

#include <cstdint>
#include <new>
#include <stdexcept>
#include <utility>

namespace tinyinfer {

// Buffer implementation
// 申请内存
Buffer::Buffer(std::size_t size_bytes, std::shared_ptr<Allocator> allocator, std::size_t alignment)
    : size_bytes_(size_bytes), alignment_(alignment), allocator_(std::move(allocator)) {
    if (!allocator_)
        throw std::invalid_argument("buffer allocator must not be null");
    if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0) {
        throw std::invalid_argument("buffer alignment must be a non-zero power of two");
    }
    if (size_bytes_ > 0) {
        data_ = allocator_->allocate(size_bytes_, alignment_);
        if (data_ == nullptr)
            throw std::bad_alloc();
    }
}

// 释放内存
Buffer::Buffer(std::shared_ptr<const void> view, std::size_t bytes, std::size_t alignment)
    : size_bytes_(bytes), alignment_(alignment), allocator_(default_allocator()),
      view_(std::move(view)) {
    if (!view_ || !alignment || (alignment & (alignment - 1)) ||
        reinterpret_cast<std::uintptr_t>(view_.get()) % alignment)
        throw std::invalid_argument("invalid read-only buffer");
}

void* Buffer::data() {
    if (view_)
        throw std::logic_error("cannot modify read-only buffer");
    return data_;
}

Buffer::~Buffer() {
    if (!view_)
        allocator_->deallocate(data_, size_bytes_, alignment_);
}

} // namespace tinyinfer
