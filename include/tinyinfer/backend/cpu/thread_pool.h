#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace tinyinfer::cpu {

enum class ThreadPolicy { Fixed, Adaptive, Hybrid };
// Waiting is independent of the projection size policy.
enum class SpinPolicy { Fixed, Adaptive, LoadAware };
enum class CoreAffinity { Unbound, Performance, Efficiency, PerformanceFirst };

// One allowed logical CPU per physical core, without SMT siblings.
// Empty if the OS does not expose distinct classes in a single group.
std::vector<unsigned> core_cpus(CoreAffinity affinity);

// A synchronous team including the submitting thread. Concurrent submissions
// serialize. Nested calls execute inline. The callback must be thread-safe.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads, ThreadPolicy policy = ThreadPolicy::Fixed);
    // Explicit pinning requires enough distinct cores. The submitting
    // thread's previous mask is restored before parallel_for returns.
    ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity);
    // A zero budget keeps blocking waits. Spin only after work or before joining.
    ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity, unsigned spin_us);
    // Adaptive budgets never exceed spin_us. Zero still uses blocking waits.
    ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity, unsigned spin_us,
               SpinPolicy spin_policy);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    std::size_t size() const noexcept;
    ThreadPolicy policy() const noexcept;
    // LoadAware pools track worker entry cost, including when tracing is off.
    bool load_aware() const noexcept;
    std::size_t attention_threads(std::size_t limit, std::size_t head_tokens) const noexcept;
    // Optional pool-wide diagnostics. Call between submissions, outside tasks.
    // Last worker entry overlaps useful work and is not additive wall time.
    struct DispatchProfile {
        std::size_t submissions = 0;
        // Changes between successive task-entry samples on each participant.
        std::size_t cpu_samples = 0, migrations = 0;
        std::uint64_t last_worker_ns = 0;
        // Sum of assigned budgets, not elapsed spin time. Excludes the caller.
        std::uint64_t worker_budget_us = 0, worker_tasks = 0;
    };
    // Optionally retain the first trace_limit parallel submissions, in order.
    // Single-participant tasks have no worker entry and produce no sample.
    struct DispatchSample { std::size_t team; std::uint64_t last_worker_ns; };
    void begin_dispatch_profile(std::size_t trace_limit = 0);
    DispatchProfile end_dispatch_profile(std::vector<DispatchSample>* trace = nullptr);
    // Hold the caller on its assigned core across several submissions.
    // Construct and destroy on the same thread, in stack order.
    class CallerBinding {
    public:
        explicit CallerBinding(const ThreadPool* pool);
        ~CallerBinding();
        CallerBinding(const CallerBinding&) = delete;
        CallerBinding& operator=(const CallerBinding&) = delete;
    private:
        std::uintptr_t previous_ = 0, outer_ = 0;
    };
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
