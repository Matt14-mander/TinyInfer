#pragma once

#include <cstddef>
#include <functional>
#include <memory>

namespace tinyinfer::cpu {

enum class ThreadPolicy { Fixed, Adaptive };

// A synchronous team including the submitting thread. Concurrent submissions
// serialize. Nested calls execute inline. The callback must be thread-safe.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads, ThreadPolicy policy = ThreadPolicy::Fixed);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    std::size_t size() const noexcept;
    ThreadPolicy policy() const noexcept;
    // One contiguous [begin,end) range per participant. Joins all ranges
    // before propagating an exception to the caller.
    void parallel_for(std::size_t count,
                      const std::function<void(std::size_t, std::size_t)>& task,
                      std::size_t max_threads = 0);  // zero selects the whole pool
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinyinfer::cpu
