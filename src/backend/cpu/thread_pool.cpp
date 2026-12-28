#include "tinyinfer/backend/cpu/thread_pool.h"
#include "spin_history.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#if defined(__i386__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif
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
#elif defined(__linux__)
#include <sched.h>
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
    struct alignas(64) Signal {
        std::atomic<bool> ready{false};
        bool notify = false; // Used only by the serialized submitter.
        bool parked = false; // Protected by state, including the transition to wait.
    };
    const unsigned spin_us;
    const bool adaptive, load_aware;
    detail::DispatchPressure pressure;
    std::atomic<bool> congested{false};
    unsigned current_cap = 0;
    std::vector<Signal> signals;
    std::atomic<std::size_t> remaining{0};
    std::atomic<bool> stopping{false};
    std::size_t epoch = 0, pending = 0, count = 0, team = 0;
    const Task* task = nullptr;
    std::exception_ptr error;

    Impl(std::size_t threads, ThreadPolicy mode, CoreAffinity affinity, unsigned spin, SpinPolicy wait)
        : policy(mode), cpus(core_cpus(affinity)), wake(mode != ThreadPolicy::Fixed && threads
                                ? 1 + (threads - 1) / group_size : 0),
          spin_us(spin), adaptive(wait != SpinPolicy::Fixed),
          load_aware(wait == SpinPolicy::LoadAware), signals(spin ? threads : 0) {
        if (!threads) throw std::invalid_argument("thread count must be positive");
        if (affinity != CoreAffinity::Unbound && cpus.size() < threads)
            throw std::invalid_argument("insufficient allowed cores for requested affinity");
        if (load_aware) stamps.resize(threads);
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
            // Interrupt even a long configured spin budget on destruction.
            for (auto& signal : signals) signal.ready.store(true, std::memory_order_release);
        }
        start.notify_all();
        for (auto& event : wake) event.notify_all();
        for (auto& worker : workers) worker.join();
    }

    using Clock = std::chrono::steady_clock;
    // Written under submit, read by participating workers only between
    // ready.acquire and the completion barrier.
    Clock::time_point previous_join{}, published{};
    std::size_t previous_team = 0;
    std::uint64_t gap_us = 0;
    detail::SpinHistory caller_history;
    static std::uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    }

    struct alignas(64) Stamp {
        Clock::time_point time;
        unsigned budget = 0;
        int cpu = -1;
        std::size_t samples = 0, moves = 0;
    };
    bool profiling = false;
    std::vector<Stamp> stamps;
    DispatchProfile profile{};
    std::size_t trace_limit = 0;
    std::vector<DispatchSample> trace;

    void record_dispatch() {
        if (stamps.empty() || team <= 1) return;
        auto last = stamps[1].time;
        for (std::size_t id = 2; id < team; ++id) last = std::max(last, stamps[id].time);
        const std::uint64_t ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(last - stamps[0].time).count();
        if (load_aware) {
            pressure.observe(ns / 1000);
            congested.store(pressure.high, std::memory_order_relaxed);
        }
        if (!profiling) return;
        for (std::size_t id = 1; id < team; ++id) profile.worker_budget_us += stamps[id].budget;
        profile.worker_tasks += team - 1;
        ++profile.submissions;
        profile.last_worker_ns += ns;
        if (trace.size() < trace_limit) trace.push_back({team, ns});
    }

    void execute(std::size_t id) {
        if (id && !stamps.empty()) stamps[id].time = Clock::now();
        if (profiling) {
            int cpu = -1;
#ifdef _WIN32
            cpu = static_cast<int>(GetCurrentProcessorNumber());
#elif defined(__linux__)
            cpu = sched_getcpu();
#endif
            if (cpu >= 0) {
                auto& sample = stamps[id];
                if (sample.cpu >= 0 && sample.cpu != cpu) ++sample.moves;
                sample.cpu = cpu;
                ++sample.samples;
            }
        }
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

    template<class Ready>
    bool spin_until(Ready ready, unsigned budget) const {
        if (ready()) return true;
        if (!budget) return false;
        const auto limit = Clock::now() + std::chrono::microseconds(budget);
        do {
            for (int i = 0; i < 16; ++i) {
                if (ready()) return true;
#if defined(__i386__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86)
                _mm_pause();
#elif defined(__aarch64__)
                __asm__ volatile("yield");
#else
                std::this_thread::yield();
#endif
            }
        } while (Clock::now() < limit);
        return ready();
    }

    void spin_worker(std::size_t id, std::condition_variable& event) {
        auto& signal = signals[id];
        auto ready = [&] { return signal.ready.load(std::memory_order_acquire); };
        detail::SpinHistory history;
        Clock::time_point finished{};
        unsigned budget = 0;
        for (;;) {
            if (!spin_until(ready, budget)) {
                std::unique_lock<std::mutex> lock(state);
                signal.parked = true;
                event.wait(lock, [&] { return stopping || ready(); });
                signal.parked = false;
            }
            if (stopping.load(std::memory_order_relaxed)) return;
            signal.ready.store(false, std::memory_order_relaxed);
            budget = spin_us;
            if (adaptive) {
                // Exclude wake-up latency: sleeping must not bias future
                // predictions towards even shorter spin budgets.
                if (finished != Clock::time_point{}) history.observe(elapsed_us(finished, published), spin_us);
                budget = history.budget(current_cap, team, gap_us, previous_team == team);
            }
            if (!stamps.empty()) stamps[id].budget = budget;
            execute(id);
            if (adaptive) finished = Clock::now();
            // The last decrement publishes every worker's output to the caller.
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(state);
                done.notify_one();
            }
        }
    }

    void worker(std::size_t id) {
        auto& event = wake.empty() ? start : wake[id / group_size];
        if (spin_us) return spin_worker(id, event);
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
    : ThreadPool(threads, policy, affinity, 0) {}
ThreadPool::ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity, unsigned spin_us)
    : ThreadPool(threads, policy, affinity, spin_us, SpinPolicy::Fixed) {}
ThreadPool::ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity, unsigned spin_us,
                       SpinPolicy spin_policy)
    : impl_(std::make_unique<Impl>(threads, policy, affinity, spin_us, spin_policy)) {}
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

bool ThreadPool::load_aware() const noexcept { return impl_->load_aware; }

std::size_t ThreadPool::attention_threads(std::size_t limit, std::size_t work) const noexcept {
    if (!load_aware()) return limit;
    return detail::DispatchPressure::lanes(limit, work, impl_->congested.load(std::memory_order_relaxed));
}

void ThreadPool::begin_dispatch_profile(std::size_t trace_limit) {
    if (in_team) throw std::logic_error("cannot change profiling during a task");
    std::lock_guard<std::mutex> lock(impl_->submit);
    impl_->trace.reserve(trace_limit);
    impl_->trace.clear();
    impl_->trace_limit = trace_limit;
    impl_->stamps.assign(size(), {});
    impl_->profiling = true;
    impl_->profile = {};
}

ThreadPool::DispatchProfile ThreadPool::end_dispatch_profile(std::vector<DispatchSample>* trace) {
    if (in_team) throw std::logic_error("cannot change profiling during a task");
    std::lock_guard<std::mutex> lock(impl_->submit);
    if (impl_->profiling) {
        for (const auto& stamp : impl_->stamps) {
            impl_->profile.cpu_samples += stamp.samples;
            impl_->profile.migrations += stamp.moves;
        }
    }
    impl_->profiling = false;
    if (!load_aware()) impl_->stamps.clear();
    if (trace) *trace = std::move(impl_->trace);
    impl_->trace_limit = 0;
    return impl_->profile;
}

void ThreadPool::parallel_for(std::size_t count, const Task& task, std::size_t max_threads) {
    if (!count) return;
    if (in_team) return task(0, count);
    auto& p = *impl_;
    std::lock_guard<std::mutex> submission(p.submit);
    CallerBinding caller(this);
    std::unique_lock<std::mutex> lock(p.state);
    if (!p.stamps.empty()) p.stamps[0].time = Impl::Clock::now();
    p.task = &task;
    p.count = count;
    p.error = nullptr;
    p.team = std::min(count, max_threads ? std::min(size(), max_threads) : size());
    if (p.spin_us) {
        if (p.adaptive) {
            p.current_cap = p.load_aware && p.pressure.high ? 0 : p.spin_us;
            p.published = Impl::Clock::now();
            p.gap_us = p.previous_join == Impl::Clock::time_point{} ? 0 :
                Impl::elapsed_us(p.previous_join, p.published);
        }
        p.remaining.store(p.team - 1, std::memory_order_relaxed);
        // Publish only to participants. A spinning worker may skip arbitrary
        // smaller teams without touching their task or joining their barrier.
        for (std::size_t id = 1; id < p.team; ++id) {
            auto& signal = p.signals[id];
            signal.notify = signal.parked;
            signal.ready.store(true, std::memory_order_release);
        }
        lock.unlock();
        // Woken groups can acquire state immediately while the next group wakes.
        std::condition_variable* notified = nullptr;
        for (std::size_t id = 1; id < p.team; ++id) {
            if (!p.signals[id].notify) continue;
            auto& event = p.wake.empty() ? p.start : p.wake[id / Impl::group_size];
            if (&event != notified) event.notify_all();
            notified = &event;
        }
        p.execute(0);
        auto complete = [&] { return !p.remaining.load(std::memory_order_acquire); };
        const auto budget = p.adaptive ?
            p.caller_history.budget(p.current_cap, p.team, p.gap_us, p.previous_team == p.team) : p.spin_us;
        const auto start = p.adaptive ? Impl::Clock::now() : Impl::Clock::time_point{};
        if (!p.spin_until(complete, budget)) {
            lock.lock();
            p.done.wait(lock, complete);
        }
        if (p.adaptive) {
            p.previous_join = Impl::Clock::now();
            p.previous_team = p.team;
            if (p.team > 1) p.caller_history.observe(Impl::elapsed_us(start, p.previous_join), p.spin_us);
        }
    } else {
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
    }
    p.record_dispatch();
    p.task = nullptr;
    if (p.error) std::rethrow_exception(p.error);
}

}  // namespace tinyinfer::cpu
