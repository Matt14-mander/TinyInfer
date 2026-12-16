#pragma once

#include <cstddef>
#include <functional>
#include <memory>

namespace tinyinfer::cpu {

// A synchronous team including the submitting thread. Concurrent submissions
// serialize. Nested calls execute inline. The callback must be thread-safe.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    std::size_t size() const noexcept;
    // One contiguous [begin,end) range per participant. Joins all ranges
    // before propagating an exception to the caller.
    void parallel_for(std::size_t count,
                      const std::function<void(std::size_t, std::size_t)>& task);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinyinfer::cpu
