#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace miniprefix {
enum class SchedulePhase { Prefill, Decode };
struct ScheduledRequest {
    std::size_t active_index;
    SchedulePhase phase;
};
struct SchedulerConfig {
    int max_batch_size = 2, token_budget = 32, prefill_chunk = 16;
    std::uint32_t decode_target_us = 0; // Zero preserves fixed scheduling.
    bool joint_latency = false;
    bool auto_latency = false;
};

// Per-engine feedback, in microseconds. Mixed samples update the marginal
// Prefill estimate only. A pure Decode step anchors the shared batch cost.
class ExecutionCostModel {
    double decode_us_ = 15000, prefill_us_ = 1000;

public:
    double decode_us(std::size_t rows) const;
    double prefill_token_us() const {
        return prefill_us_;
    }
    void observe(std::size_t decode, std::size_t prefill, double elapsed_us);
};

// One iteration's stable candidate order and input budget. Resolve each chunk
// only after Engine restores that request's prefix: an earlier request may
// publish a reusable prefix in the same iteration. No request/device ownership.
enum class SchedulePolicy { Fixed, Dynamic, Joint };
enum class ScheduleReason { Manual, Single, Light, Busy, Pressure, Service };
class SchedulePlan {
    friend class Scheduler;
    std::vector<ScheduledRequest> order_;
    SchedulePolicy policy_ = SchedulePolicy::Fixed;
    ScheduleReason reason_ = ScheduleReason::Manual;
    double target_us_ = 0;
    std::size_t remaining_, chunk_, prefills_ = 0;
    bool dynamic_ = false;
    std::vector<std::size_t> weights_;
    std::size_t weight_sum_ = 0;
    void balance(const SchedulerConfig&,
                 const ExecutionCostModel&,
                 std::size_t decode,
                 std::size_t turn,
                 const std::vector<double>& waits,
                 double pressure);
    SchedulePlan(const std::vector<SchedulePhase>& phases,
                 const SchedulerConfig& config,
                 const ExecutionCostModel&,
                 std::size_t turn,
                 const std::vector<double>& waits,
                 double pressure);

public:
    SchedulePolicy policy() const {
        return policy_;
    }
    ScheduleReason reason() const {
        return reason_;
    }
    double target_us() const {
        return target_us_;
    }
    std::size_t remaining() const {
        return remaining_;
    }
    const std::vector<ScheduledRequest>& order() const;
    bool has_budget() const;
    std::size_t take_input(SchedulePhase phase, std::size_t unprefilled_tokens);
};

class Scheduler {
    SchedulerConfig config_;
    ExecutionCostModel costs_;
    double pressure_ = 0;
    unsigned cooldown_ = 0;

public:
    explicit Scheduler(SchedulerConfig config);
    // Engine moves this many requests from the front of its waiting queue once
    // at the iteration boundary, never refilling after a same-step completion.
    std::size_t admission_count(std::size_t active, std::size_t waiting) const;
    SchedulePlan plan(const std::vector<SchedulePhase>& active_phases,
                      std::size_t turn = 0,
                      const std::vector<double>& waits_us = {},
                      std::size_t waiting = 0) const;
    void observe(std::size_t decode, std::size_t prefill, double elapsed_us);
    const ExecutionCostModel& costs() const {
        return costs_;
    }
};
} // namespace miniprefix
