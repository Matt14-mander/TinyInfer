#include "tinyinfer/backend/cpu/thread_pool.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace tinyinfer::cpu {
std::vector<unsigned> core_cpus(CoreAffinity affinity) {
    if (affinity == CoreAffinity::Unbound) return {};
#ifdef _WIN32
    DWORD_PTR allowed = 0, system = 0;
    if (GetActiveProcessorGroupCount() != 1 ||
        !GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system)) return {};
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (!bytes) return {};
    std::vector<unsigned char> data(bytes);
    using Info = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<Info*>(data.data()), &bytes)) return {};
    std::vector<std::pair<unsigned, DWORD_PTR>> cores;
    unsigned lowest = 255, highest = 0;
    for (DWORD offset = 0; offset < bytes;) {
        const auto* info = reinterpret_cast<const Info*>(data.data() + offset);
        if (!info->Size || info->Size > bytes - offset) return {};
        const auto& core = info->Processor;
        const unsigned rank = core.EfficiencyClass;
        lowest = std::min(lowest, rank);
        highest = std::max(highest, rank);
        cores.emplace_back(rank, core.GroupMask[0].Mask & allowed);
        offset += info->Size;
    }
    if (lowest >= highest) return {};
    std::vector<unsigned> result;
    for (auto rank : {highest, lowest}) {
        if ((affinity == CoreAffinity::Performance && rank != highest) ||
            (affinity == CoreAffinity::Efficiency && rank != lowest)) continue;
        for (auto [level, mask] : cores) {
            if (level != rank || !mask) continue;
            unsigned bit = 0;
            while (!(mask & 1)) { mask >>= 1; ++bit; }
            result.push_back(bit);
        }
    }
    return result;
#else
    return {};
#endif
}

namespace {
thread_local bool in_team = false;
using Task = std::function<void(std::size_t, std::size_t)>;

#ifdef _WIN32
DWORD_PTR pin(HANDLE thread, unsigned cpu) {
    const auto previous = SetThreadAffinityMask(thread, DWORD_PTR{1} << cpu);
    if (!previous) throw std::system_error(GetLastError(), std::system_category(), "CPU affinity");
    return previous;
}

thread_local DWORD_PTR bound_mask = 0;
#endif
}

struct ThreadPool::Impl {
    std::vector<std::thread> workers;
    std::mutex submit, state;
    std::condition_variable start, done;
    const ThreadPolicy policy;
    const std::vector<unsigned> cpus;
    // One notification per four-thread group, including the caller in
    // group zero. Only members below team participate in the barrier.
    static constexpr std::size_t group_size = 4;
    std::vector<std::condition_variable> wake;
    bool stopping = false;
    std::size_t epoch = 0, pending = 0, count = 0, team = 0;
    const Task* task = nullptr;
    std::exception_ptr error;

    Impl(std::size_t threads, ThreadPolicy mode, CoreAffinity affinity)
        : policy(mode), cpus(core_cpus(affinity)), wake(mode != ThreadPolicy::Fixed && threads
                                ? 1 + (threads - 1) / group_size : 0) {
        if (!threads) throw std::invalid_argument("thread count must be positive");
        if (affinity != CoreAffinity::Unbound && cpus.size() < threads)
            throw std::invalid_argument("insufficient allowed cores for requested affinity");
        workers.reserve(threads - 1);
        try {
            for (std::size_t id = 1; id < threads; ++id) {
                workers.emplace_back([this, id] { worker(id); });
#ifdef _WIN32
                if (!cpus.empty()) pin(workers.back().native_handle(), cpus[id]);
#endif
            }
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
    : ThreadPool(threads, policy, CoreAffinity::Unbound) {}
ThreadPool::ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity)
    : impl_(std::make_unique<Impl>(threads, policy, affinity)) {}
ThreadPool::~ThreadPool() = default;
std::size_t ThreadPool::size() const noexcept { return impl_->workers.size() + 1; }
ThreadPolicy ThreadPool::policy() const noexcept { return impl_->policy; }

ThreadPool::CallerBinding::CallerBinding(const ThreadPool* pool) {
#ifdef _WIN32
    if (!pool || pool->impl_->cpus.empty() || in_team) return;
    const auto cpu = pool->impl_->cpus.front();
    const auto mask = DWORD_PTR{1} << cpu;
    if (mask == bound_mask) return;
    previous_ = pin(GetCurrentThread(), cpu);
    outer_ = bound_mask;
    bound_mask = mask;
#else
    (void)pool;
#endif
}

ThreadPool::CallerBinding::~CallerBinding() {
#ifdef _WIN32
    if (previous_) {
        SetThreadAffinityMask(GetCurrentThread(), previous_);
        bound_mask = outer_;
    }
#endif
}

void ThreadPool::parallel_for(std::size_t count, const Task& task, std::size_t max_threads) {
    if (!count) return;
    if (in_team) return task(0, count);
    auto& p = *impl_;
    std::lock_guard<std::mutex> submission(p.submit);
    CallerBinding caller(this);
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
