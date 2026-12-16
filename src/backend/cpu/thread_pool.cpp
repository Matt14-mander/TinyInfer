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
    bool stopping = false;
    std::size_t epoch = 0, pending = 0, count = 0;
    const Task* task = nullptr;
    std::exception_ptr error;

    explicit Impl(std::size_t threads) {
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
        for (auto& worker : workers) worker.join();
    }

    void execute(std::size_t id) {
        const auto team = workers.size() + 1;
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
        std::size_t seen = 0;
        std::unique_lock<std::mutex> lock(state);
        for (;;) {
            start.wait(lock, [&] { return stopping || seen != epoch; });
            if (stopping) return;
            seen = epoch;
            lock.unlock();
            execute(id);
            lock.lock();
            if (--pending == 0) done.notify_one();
        }
    }
};

ThreadPool::ThreadPool(std::size_t threads) : impl_(std::make_unique<Impl>(threads)) {}
ThreadPool::~ThreadPool() = default;
std::size_t ThreadPool::size() const noexcept { return impl_->workers.size() + 1; }

void ThreadPool::parallel_for(std::size_t count, const Task& task) {
    if (!count) return;
    if (in_team) return task(0, count);
    auto& p = *impl_;
    std::lock_guard<std::mutex> submission(p.submit);
    std::unique_lock<std::mutex> lock(p.state);
    p.task = &task;
    p.count = count;
    p.error = nullptr;
    p.pending = size() - 1;
    ++p.epoch;
    lock.unlock();
    p.start.notify_all();
    p.execute(0);
    lock.lock();
    p.done.wait(lock, [&] { return !p.pending; });
    p.task = nullptr;
    if (p.error) std::rethrow_exception(p.error);
}

}  // namespace tinyinfer::cpu
