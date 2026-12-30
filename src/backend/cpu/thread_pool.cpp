#include "tinyinfer/backend/cpu/thread_pool.h"
#include "spin_history.h"
#include "thread_affinity.h"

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

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace tinyinfer::cpu {
namespace {
thread_local bool in_team = false;
using Task = std::function<void(std::size_t, std::size_t)>;

int current_cpu() noexcept {
#ifdef _WIN32
    return static_cast<int>(GetCurrentProcessorNumber());
#elif defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}
} // namespace

struct ThreadPool::Impl {
    using Clock = std::chrono::steady_clock;
    static std::uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    }

    // A dispatch lives on its caller's stack. Completion is published under
    // state, so the last worker cannot race destruction of the condition variable.
    struct Dispatch {
        const Task& task;
        const std::size_t count;
        std::size_t team = 1;
        std::atomic<std::size_t> remaining{0};
        std::condition_variable done;
        std::exception_ptr error;
        Clock::time_point published{};
        std::uint64_t gap_us = 0, last_worker_ns = 0;
        unsigned cap = 0;
        bool repeated = false;
        Dispatch(const Task& fn, std::size_t n) : task(fn), count(n) {}
    };

    // Lane zero is caller-only. Any idle worker lane can instead be leased
    // by another submitter. No extra worker threads or unbounded work queues.
    // Keep independent workers polling separate cache lines.
    struct alignas(64) Lane {
        std::atomic<Dispatch*> job{nullptr};
        std::condition_variable wake;
        std::size_t rank = 0;
        bool busy = false, parked = false;
        int last_cpu = -1;
        detail::SpinHistory caller_history;
    };
    std::vector<std::thread> workers;
    std::vector<Lane> lanes;
    const ThreadPolicy policy;
    const CoreAffinity affinity;
    const std::vector<unsigned> cpus;
    const unsigned spin_us;
    const bool adaptive, load_aware;
    std::mutex state;
    std::condition_variable available;
    // A single broadcast after unlocking avoids a lock convoy for small
    // blocking teams. Large and spinning pools wake only selected workers.
    std::condition_variable group_wake;
    bool grouped() const {
        return !spin_us && lanes.size() <= 8;
    }
    std::size_t idle, active = 0, waiting = 0, next_ticket = 0, turn = 0;
    std::size_t started = 0;
    std::exception_ptr startup_error;
    std::atomic<bool> stopping{false};
    detail::DispatchPressure pressure;
    std::atomic<bool> congested{false};
    Clock::time_point previous_join{};
    std::size_t previous_team = 0;
    bool profiling = false;
    DispatchProfile profile{};
    std::size_t trace_limit = 0;
    std::vector<DispatchSample> trace;

    Impl(std::size_t threads,
         ThreadPolicy mode,
         CoreAffinity placement,
         unsigned spin,
         SpinPolicy wait)
        : lanes(threads), policy(mode), affinity(placement), cpus(core_cpus(affinity)),
          spin_us(spin), adaptive(spin && wait != SpinPolicy::Fixed),
          load_aware(wait == SpinPolicy::LoadAware), idle(threads) {
        if (!threads)
            throw std::invalid_argument("thread count must be positive");
        if (affinity != CoreAffinity::Unbound && cpus.size() < threads)
            throw std::invalid_argument("insufficient allowed cores for requested affinity");
        workers.reserve(threads - 1);
        try {
            for (std::size_t id = 1; id < threads; ++id)
                workers.emplace_back([this, id] { worker(id); });
            if (!cpus.empty()) {
                std::unique_lock<std::mutex> lock(state);
                available.wait(lock, [&] { return started == workers.size(); });
                if (startup_error)
                    std::rethrow_exception(startup_error);
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Impl() {
        stop();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(state);
            stopping.store(true, std::memory_order_release);
        }
        group_wake.notify_all();
        for (auto& lane : lanes)
            lane.wake.notify_one();
        for (auto& worker : workers)
            worker.join();
    }

    template <class Ready> bool spin_until(Ready ready, unsigned budget) const {
        if (ready())
            return true;
        if (!budget)
            return false;
        const auto limit = Clock::now() + std::chrono::microseconds(budget);
        do {
            for (int i = 0; i < 16; ++i) {
                if (ready())
                    return true;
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

    // A caller owns rank zero in its own dispatch, regardless of its physical lane.
    static std::exception_ptr execute(const Dispatch& job, std::size_t rank) noexcept {
        const auto base = job.count / job.team, extra = job.count % job.team;
        const auto begin = rank * base + std::min(rank, extra);
        in_team = true;
        try {
            job.task(begin, begin + base + (rank < extra));
        } catch (...) {
            in_team = false;
            return std::current_exception();
        }
        in_team = false;
        return {};
    }

    // Called under state. Release capacity as each range finishes, even if
    // another range of the same submission is still running.
    void release(Lane& lane, Dispatch& job, std::exception_ptr error, int cpu) {
        if (error && !job.error)
            job.error = std::move(error);
        if (cpu >= 0) {
            if (lane.last_cpu >= 0 && lane.last_cpu != cpu)
                ++profile.migrations;
            lane.last_cpu = cpu;
            ++profile.cpu_samples;
        }
        lane.busy = false;
        ++idle;
        if (waiting)
            available.notify_all();
    }

    void worker(std::size_t id) {
        std::unique_ptr<detail::ThreadBinding> placement;
        if (!cpus.empty()) {
            std::exception_ptr error;
            try {
                placement = detail::ThreadBinding::bind(affinity, cpus[id], true);
            } catch (...) {
                error = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(state);
            if (error)
                startup_error = error;
            ++started;
            available.notify_one();
            if (error)
                return;
        }
        auto& lane = lanes[id];
        auto& event = grouped() ? group_wake : lane.wake;
        detail::SpinHistory history;
        Clock::time_point finished{};
        unsigned budget = 0;
        auto ready = [&] {
            return lane.job.load(std::memory_order_acquire) ||
                   stopping.load(std::memory_order_acquire);
        };
        std::unique_lock<std::mutex> lock(state);
        for (;;) {
            if (budget) {
                lock.unlock();
                if (!spin_until(ready, budget))
                    lock.lock();
            }
            if (lock.owns_lock()) {
                lane.parked = true;
                event.wait(lock, ready);
                lane.parked = false;
                lock.unlock();
            }
            if (stopping.load(std::memory_order_acquire))
                return;
            auto& job = *lane.job.load(std::memory_order_acquire);
            const auto entry = profiling || load_aware ? Clock::now() : Clock::time_point{};
            const int cpu = profiling ? current_cpu() : -1;
            budget = spin_us;
            if (adaptive) {
                if (finished != Clock::time_point{})
                    history.observe(elapsed_us(finished, job.published), spin_us);
                budget = history.budget(job.cap, job.team, job.gap_us, job.repeated);
            }
            auto error = execute(job, lane.rank);
            if (adaptive)
                finished = Clock::now();
            lock.lock();
            if (profiling || load_aware) {
                const auto delay =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(entry - job.published)
                        .count();
                job.last_worker_ns = std::max(job.last_worker_ns, std::uint64_t(delay));
                if (profiling)
                    profile.worker_budget_us += budget;
            }
            lane.job.store(nullptr, std::memory_order_relaxed);
            release(lane, job, std::move(error), cpu);
            if (job.remaining.fetch_sub(1, std::memory_order_release) == 1)
                job.done.notify_one();
        }
    }

    std::size_t acquire(std::unique_lock<std::mutex>& lock) {
        // Only queue when saturated. A stream of short jobs cannot bypass a
        // caller that was already waiting for capacity.
        if (!idle || waiting) {
            const auto ticket = next_ticket++;
            ++waiting;
            available.wait(lock, [&] { return idle && ticket == turn; });
            --waiting;
            ++turn;
            if (waiting)
                available.notify_all();
        }
        std::size_t id = 0;
        while (lanes[id].busy)
            ++id;
        return id;
    }

    void submit(Dispatch& job, std::size_t limit) {
        std::unique_lock<std::mutex> lock(state);
        const auto id = acquire(lock);
        auto placement = cpus.empty() ? nullptr : detail::ThreadBinding::bind(affinity, cpus[id]);
        auto& caller = lanes[id];
        caller.busy = true;
        ++active;
        const auto demand = active + waiting;
        const auto share = 1 + (lanes.size() - 1) / demand;
        const auto capacity = idle > waiting ? idle - waiting : 1;
        job.team = std::min({limit, job.count, capacity, share});
        idle -= job.team;
        job.remaining.store(job.team - 1, std::memory_order_relaxed);
        if (adaptive || load_aware || profiling)
            job.published = Clock::now();
        if (adaptive) {
            job.cap = load_aware && pressure.high ? 0 : spin_us;
            job.repeated = previous_team == job.team;
            if (previous_join != Clock::time_point{})
                job.gap_us = elapsed_us(previous_join, job.published);
        }
        for (std::size_t rank = 1, i = 1; rank < job.team; ++i) {
            auto& lane = lanes[i];
            if (lane.busy)
                continue;
            lane.busy = true;
            lane.rank = rank++;
            lane.job.store(&job, std::memory_order_release);
            if (!grouped() && lane.parked)
                lane.wake.notify_one();
        }
        lock.unlock();
        if (grouped() && job.team > 1)
            group_wake.notify_all();

        const int cpu = profiling ? current_cpu() : -1;
        auto error = execute(job, 0);
        lock.lock();
        const auto budget =
            adaptive ? caller.caller_history.budget(job.cap, job.team, job.gap_us, job.repeated)
                     : spin_us;
        release(caller, job, std::move(error), cpu);
        auto complete = [&] { return !job.remaining.load(std::memory_order_acquire); };
        if (!complete()) {
            const auto start = adaptive ? Clock::now() : Clock::time_point{};
            if (budget) {
                lock.unlock();
                spin_until(complete, budget);
                lock.lock();
            }
            job.done.wait(lock, complete);
            if (adaptive)
                caller.caller_history.observe(elapsed_us(start, Clock::now()), spin_us);
        }
        --active;
        if (adaptive) {
            previous_join = Clock::now();
            previous_team = job.team;
        }
        if (job.team > 1) {
            if (load_aware) {
                pressure.observe(job.last_worker_ns / 1000);
                congested.store(pressure.high, std::memory_order_relaxed);
            }
            if (profiling) {
                ++profile.submissions;
                profile.worker_tasks += job.team - 1;
                profile.last_worker_ns += job.last_worker_ns;
                if (trace.size() < trace_limit)
                    trace.push_back({job.team, job.last_worker_ns});
            }
        }
        lock.unlock();
        if (job.error)
            std::rethrow_exception(job.error);
    }
};

ThreadPool::ThreadPool(std::size_t threads, ThreadPolicy policy)
    : ThreadPool(threads, policy, CoreAffinity::Unbound) {}
ThreadPool::ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity)
    : ThreadPool(threads, policy, affinity, 0) {}
ThreadPool::ThreadPool(std::size_t threads,
                       ThreadPolicy policy,
                       CoreAffinity affinity,
                       unsigned spin_us)
    : ThreadPool(threads, policy, affinity, spin_us, SpinPolicy::Fixed) {}
ThreadPool::ThreadPool(std::size_t threads,
                       ThreadPolicy policy,
                       CoreAffinity affinity,
                       unsigned spin_us,
                       SpinPolicy spin_policy)
    : impl_(std::make_unique<Impl>(threads, policy, affinity, spin_us, spin_policy)) {}
ThreadPool::~ThreadPool() = default;
std::size_t ThreadPool::size() const noexcept {
    return impl_->workers.size() + 1;
}
ThreadPolicy ThreadPool::policy() const noexcept {
    return impl_->policy;
}

ThreadPool::CallerBinding::CallerBinding(const ThreadPool* pool) {
    if (!pool || pool->impl_->cpus.empty() || in_team)
        return;
    binding_ = detail::ThreadBinding::bind(pool->impl_->affinity, pool->impl_->cpus.front());
}

ThreadPool::CallerBinding::~CallerBinding() = default;

bool ThreadPool::load_aware() const noexcept {
    return impl_->load_aware;
}

std::size_t ThreadPool::attention_threads(std::size_t limit, std::size_t work) const noexcept {
    if (!load_aware())
        return limit;
    return detail::DispatchPressure::lanes(
        limit, work, impl_->congested.load(std::memory_order_relaxed));
}

void ThreadPool::begin_dispatch_profile(std::size_t trace_limit) {
    std::lock_guard<std::mutex> lock(impl_->state);
    if (in_team || impl_->active)
        throw std::logic_error("cannot change profiling during a task");
    impl_->trace.reserve(trace_limit);
    impl_->trace.clear();
    impl_->trace_limit = trace_limit;
    for (auto& lane : impl_->lanes)
        lane.last_cpu = -1;
    impl_->profiling = true;
    impl_->profile = {};
}

ThreadPool::DispatchProfile ThreadPool::end_dispatch_profile(std::vector<DispatchSample>* trace) {
    std::lock_guard<std::mutex> lock(impl_->state);
    if (in_team || impl_->active)
        throw std::logic_error("cannot change profiling during a task");
    impl_->profiling = false;
    if (trace)
        *trace = std::move(impl_->trace);
    impl_->trace_limit = 0;
    return impl_->profile;
}

void ThreadPool::parallel_for(std::size_t count, const Task& task, std::size_t max_threads) {
    if (!count)
        return;
    if (in_team)
        return task(0, count);
    Impl::Dispatch job(task, count);
    impl_->submit(job, max_threads ? max_threads : size());
}

} // namespace tinyinfer::cpu
