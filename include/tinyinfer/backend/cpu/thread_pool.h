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

// One allowed CPU per physical core when the topology is available on Linux
// or Windows. On macOS the entries are QoS scheduling slots. The OS chooses
// the actual cores.
// If classes are indistinguishable, Linux/macOS expose the same set for both.
std::vector<unsigned> core_cpus(CoreAffinity affinity);

namespace detail {
class ThreadBinding;
}

// A bounded synchronous team including each submitting thread. Concurrent
// submissions share idle lanes. Nested calls execute inline. Callbacks must
// tolerate any nonempty contiguous partition up to the requested team size.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads, ThreadPolicy policy = ThreadPolicy::Fixed);
    // Explicit placement requires enough slots. A temporary affinity mask or
    // QoS request on the submitting thread is restored before returning.
    ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity);
    // A zero budget keeps blocking waits. Spin only after work or before joining.
    ThreadPool(std::size_t threads, ThreadPolicy policy, CoreAffinity affinity, unsigned spin_us);
    // Adaptive budgets never exceed spin_us. Zero still uses blocking waits.
    ThreadPool(std::size_t threads,
               ThreadPolicy policy,
               CoreAffinity affinity,
               unsigned spin_us,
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
        // Changes between successive task-entry samples on each pool lane.
        std::size_t cpu_samples = 0, migrations = 0;
        std::uint64_t last_worker_ns = 0;
        // Sum of assigned budgets, not elapsed spin time. Excludes the caller.
        std::uint64_t worker_budget_us = 0, worker_tasks = 0;
    };
    // Optionally retain the first trace_limit parallel submissions in join order.
    // Single-participant tasks have no worker entry and produce no sample.
    struct DispatchSample {
        std::size_t team;
        std::uint64_t last_worker_ns;
    };
    void begin_dispatch_profile(std::size_t trace_limit = 0);
    DispatchProfile end_dispatch_profile(std::vector<DispatchSample>* trace = nullptr);
    // Prefer the first slot between submissions. Concurrent dispatches may
    // temporarily place this caller on another idle slot.
    // Construct and destroy on the same thread, in stack order.
    class CallerBinding {
    public:
        explicit CallerBinding(const ThreadPool* pool);
        ~CallerBinding();
        CallerBinding(const CallerBinding&) = delete;
        CallerBinding& operator=(const CallerBinding&) = delete;

    private:
        std::unique_ptr<detail::ThreadBinding> binding_;
    };
    // One contiguous [begin,end) range per participant. Joins all ranges
    // before propagating an exception to the caller.
    void parallel_for(std::size_t count,
                      const std::function<void(std::size_t, std::size_t)>& task,
                      std::size_t max_threads = 0); // zero selects the whole pool
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tinyinfer::cpu
