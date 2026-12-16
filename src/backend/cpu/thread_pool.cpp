#include "tinyinfer/backend/cpu/thread_pool.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace tinyinfer::cpu {
namespace {
thread_local bool in_team = false;
using Task = std::function<void(std::size_t, std::size_t)>;
}

struct ThreadPool::Impl {
    std::vector<std::thread> workers;
    std::mutex submit, state;
    std::condition_variable start, done;
    const ThreadPolicy policy;
    // One notification per four-thread group, including the caller in
    // group zero. Only members below team participate in the barrier.
    static constexpr std::size_t group_size = 4;
    std::vector<std::condition_variable> wake;
    bool stopping = false;
    std::size_t epoch = 0, pending = 0, count = 0, team = 0;
    const Task* task = nullptr;
    std::exception_ptr error;

    Impl(std::size_t threads, ThreadPolicy mode)
        : policy(mode), wake(mode == ThreadPolicy::Adaptive && threads
                                ? 1 + (threads - 1) / group_size : 0) {
        if (!threads) throw std::invalid_argument("thread count must be positive");
        workers.reserve(threads - 1);
        try {
            for (std::size_t id = 1; id < threads; ++id)
                workers.emplace_back([this, id] { worker(id); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Impl() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(state);
            stopping = true;
        }
        start.notify_all();
        for (auto& event : wake) event.notify_all();
        for (auto& worker : workers) worker.join();
    }

    void execute(std::size_t id) {
        const auto base = count / team, extra = count % team;
        const auto begin = id * base + std::min(id, extra);
        const auto end = begin + base + (id < extra);
        if (begin == end) return;
        in_team = true;
        try {
            (*task)(begin, end);
        } catch (...) {
            std::lock_guard<std::mutex> lock(state);
            if (!error) error = std::current_exception();
        }
        in_team = false;
    }

    void worker(std::size_t id) {
        auto& event = wake.empty() ? start : wake[id / group_size];
        std::size_t seen = 0;
        std::unique_lock<std::mutex> lock(state);
        for (;;) {
            // An idle worker may skip multiple epochs. Check membership
            // under the same lock even after a spurious wakeup.
            event.wait(lock, [&] { return stopping || (seen != epoch && id < team); });
            if (stopping) return;
            seen = epoch;
            lock.unlock();
            execute(id);
            lock.lock();
            if (--pending == 0) done.notify_one();
        }
    }
};

ThreadPool::ThreadPool(std::size_t threads, ThreadPolicy policy)
    : impl_(std::make_unique<Impl>(threads, policy)) {}
ThreadPool::~ThreadPool() = default;
std::size_t ThreadPool::size() const noexcept { return impl_->workers.size() + 1; }
ThreadPolicy ThreadPool::policy() const noexcept { return impl_->policy; }

void ThreadPool::parallel_for(std::size_t count, const Task& task, std::size_t max_threads) {
    if (!count) return;
    if (in_team) return task(0, count);
    auto& p = *impl_;
    std::lock_guard<std::mutex> submission(p.submit);
    std::unique_lock<std::mutex> lock(p.state);
    p.task = &task;
    p.count = count;
    p.error = nullptr;
    p.team = std::min(count, max_threads ? std::min(size(), max_threads) : size());
    p.pending = p.team - 1;
    ++p.epoch;
    lock.unlock();
    if (p.wake.empty()) {
        p.start.notify_all();
    } else if (p.team > 1) {
        for (std::size_t id = 0; id < p.team; id += Impl::group_size)
            p.wake[id / Impl::group_size].notify_all();
    }
    p.execute(0);
    lock.lock();
    p.done.wait(lock, [&] { return !p.pending; });
    p.task = nullptr;
    if (p.error) std::rethrow_exception(p.error);
}

}  // namespace tinyinfer::cpu
