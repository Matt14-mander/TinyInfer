#include "miniprefix/scheduler.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace miniprefix {
namespace {
// Sublinear scaling reflects shared weight reads across Decode rows.
double scale(std::size_t rows) {
    return 1.0 + 0.15 * double(rows - 1);
}
void update(double& estimate, double sample) {
    // Bound the effect of a descheduled step without ignoring repeated load.
    estimate =
        std::max(1.0, 0.75 * estimate + 0.25 * std::clamp(sample, estimate * 0.25, estimate * 4));
}
} // namespace
double ExecutionCostModel::decode_us(std::size_t rows) const {
    return rows ? decode_us_ * scale(rows) : 0;
}
void ExecutionCostModel::observe(std::size_t decode, std::size_t prefill, double elapsed_us) {
    if (!std::isfinite(elapsed_us) || elapsed_us <= 0)
        return;
    if (!prefill) {
        if (decode)
            update(decode_us_, elapsed_us / scale(decode));
    } else if (!decode || prefill >= 8) {
        // Small mixed suffixes are dominated by the error in the Decode estimate.
        update(prefill_us_, (elapsed_us - decode_us(decode)) / prefill);
    }
}
void Scheduler::observe(std::size_t decode, std::size_t prefill, double elapsed_us) {
    if (!config_.decode_target_us)
        return;
    costs_.observe(decode, prefill, elapsed_us);
    // Execution time is a proxy for the gap seen by already active streams.
    if ((config_.joint_latency || config_.auto_latency) && decode && elapsed_us > 0 &&
        std::isfinite(elapsed_us)) {
        const double overrun = std::clamp(elapsed_us / config_.decode_target_us - 1.0, 0.0, 1.0);
        pressure_ = 0.65 * pressure_ + 0.35 * overrun;
        if (overrun >= 0.2 || pressure_ >= 0.1)
            cooldown_ = 4;
        else if (cooldown_)
            --cooldown_;
    }
}
Scheduler::Scheduler(SchedulerConfig config) : config_(config) {
    if (config.auto_latency && config.joint_latency)
        throw std::invalid_argument("choose either automatic or manual joint latency");
    if ((config.auto_latency || config.joint_latency) && !config.decode_target_us)
        throw std::invalid_argument("latency policy requires a positive Decode target");
    if (config.max_batch_size < 1 || config.token_budget < 1 || config.prefill_chunk < 1)
        throw std::invalid_argument("invalid scheduler configuration");
}
std::size_t Scheduler::admission_count(std::size_t active, std::size_t waiting) const {
    const auto capacity = std::size_t(config_.max_batch_size);
    return active >= capacity ? 0 : std::min(waiting, capacity - active);
}
SchedulePlan Scheduler::plan(const std::vector<SchedulePhase>& phases,
                             std::size_t turn,
                             const std::vector<double>& waits,
                             std::size_t waiting) const {
    if (!waits.empty() && waits.size() != phases.size())
        throw std::invalid_argument("invalid wait vector");
    auto cfg = config_;
    auto reason = ScheduleReason::Manual;
    if (cfg.auto_latency) {
        const auto d = std::size_t(std::count(phases.begin(), phases.end(), SchedulePhase::Decode));
        // Never let fallback disable the tight-cap minimum service rule.
        if (d < phases.size() && d >= std::size_t(cfg.token_budget)) {
            cfg.joint_latency = true;
            reason = ScheduleReason::Service;
        } else if (phases.size() <= 1) {
            cfg.decode_target_us = 0;
            reason = ScheduleReason::Single;
        } else if (cooldown_) {
            reason = ScheduleReason::Pressure;
        } else if (waiting || phases.size() * 4 >= 3 * std::size_t(cfg.max_batch_size) ||
                   d == phases.size()) {
            reason = ScheduleReason::Busy;
        } else {
            cfg.joint_latency = true;
            reason = ScheduleReason::Light;
        }
    }
    SchedulePlan plan(phases, cfg, costs_, turn, waits, pressure_);
    plan.reason_ = reason;
    return plan;
}
SchedulePlan::SchedulePlan(const std::vector<SchedulePhase>& phases,
                           const SchedulerConfig& config,
                           const ExecutionCostModel& costs,
                           std::size_t turn,
                           const std::vector<double>& waits,
                           double pressure)
    : remaining_(config.token_budget), chunk_(config.prefill_chunk),
      dynamic_(config.decode_target_us != 0) {
    for (auto phase : {SchedulePhase::Decode, SchedulePhase::Prefill})
        for (std::size_t i = 0; i < phases.size(); ++i)
            if (phases[i] == phase)
                order_.push_back({i, phase});
    if (!dynamic_)
        return;
    policy_ = config.joint_latency ? SchedulePolicy::Joint : SchedulePolicy::Dynamic;
    target_us_ = config.decode_target_us;
    const auto decode =
        std::size_t(std::count(phases.begin(), phases.end(), SchedulePhase::Decode));
    prefills_ = phases.size() - decode;
    if (config.joint_latency && prefills_) {
        balance(config, costs, decode, turn, waits, pressure);
        return;
    }
    // Rotate only within a phase when the hard budget cannot serve every row.
    if (remaining_ < decode)
        std::rotate(order_.begin(), order_.begin() + turn % decode, order_.begin() + decode);
    if (!prefills_ || remaining_ <= decode)
        return;
    const auto hard = remaining_ - decode;
    if (hard < prefills_)
        std::rotate(
            order_.begin() + decode, order_.begin() + decode + turn % prefills_, order_.end());
    if (!decode)
        return; // No active generation to protect.
    const double slack = std::max(0.0, config.decode_target_us - costs.decode_us(decode));
    const auto affordable = std::size_t(std::min(double(hard), slack / costs.prefill_token_us()));
    remaining_ = decode + std::min(hard, std::max(prefills_, affordable));
}
void SchedulePlan::balance(const SchedulerConfig& config,
                           const ExecutionCostModel& costs,
                           std::size_t decode,
                           std::size_t turn,
                           const std::vector<double>& waits,
                           double pressure) {
    const double target = config.decode_target_us;
    auto wait = [&](const ScheduledRequest& row) {
        const double us = waits.empty() ? 0 : waits[row.active_index];
        return std::isfinite(us) ? std::max(0.0, us) : 0.0;
    };
    auto first = order_.begin() + decode;
    double longest = 0, shortest = wait(*first);
    for (auto it = first; it != order_.end(); ++it) {
        longest = std::max(longest, wait(*it));
        shortest = std::min(shortest, wait(*it));
    }
    const double oldest = std::min(1.0, longest / (4 * target));
    // A saturated hard cap would otherwise starve even a single prompt.
    // Reserve one slot every fourth turn, rotating both phases independently.
    if (remaining_ <= decode) {
        const bool reserve = oldest >= 1 && turn % 4 == 3;
        const auto served = remaining_ - std::size_t(reserve);
        const auto offset = (turn - turn / 4) % decode;
        std::rotate(order_.begin(), order_.begin() + offset, first);
        if (!reserve)
            return;
        std::rotate(first, first + (turn / 4) % prefills_, order_.end());
        order_.erase(order_.begin() + served, first);
        return;
    }
    const auto hard = remaining_ - decode;
    if (hard < prefills_) {
        std::rotate(first, first + turn % prefills_, order_.end());
        return;
    }
    // Keep publication order. Allocate extra rows proportionally to time
    // since submission, always leaving one for each later prompt.
    for (auto it = first; it != order_.end(); ++it) {
        // Remove the common queue delay. Keep 1:3 bounds even when all
        // prompts are several seconds old, with no boost for equal waits.
        const double relative = (wait(*it) - shortest) / std::max(4 * target, longest - shortest);
        const auto weight = 16 + std::size_t(32 * relative);
        weights_.push_back(weight);
        weight_sum_ += weight;
    }
    if (!decode)
        return;
    // Suppress the age bonus when recent Decode steps already missed
    // the target. The service floor below remains independent of feedback.
    const double bonus = 0.10 * oldest * std::max(0.0, 1 - 4 * pressure);
    const double effective = target * (1 + bonus - 0.3 * pressure);
    target_us_ = effective;
    const double slack = std::max(0.0, effective - costs.decode_us(decode));
    const auto affordable = std::size_t(std::min(double(hard), slack / costs.prefill_token_us()));
    const auto floor = std::min(hard, prefills_ + std::size_t(oldest * 3));
    remaining_ = decode + std::max(floor, affordable);
}
const std::vector<ScheduledRequest>& SchedulePlan::order() const {
    return order_;
}
bool SchedulePlan::has_budget() const {
    return remaining_ != 0;
}
std::size_t SchedulePlan::take_input(SchedulePhase phase, std::size_t unprefilled_tokens) {
    if (!remaining_)
        return 0;
    if (phase == SchedulePhase::Prefill && !unprefilled_tokens)
        throw std::invalid_argument("prefill requires an uncached suffix");
    auto limit = remaining_;
    if (dynamic_ && phase == SchedulePhase::Prefill && prefills_) {
        // Restore first. A short hit leaves its unused share for later rows.
        if (weights_.empty()) {
            limit = remaining_ / prefills_ + std::size_t(remaining_ % prefills_ != 0);
        } else {
            const auto weight = weights_[weights_.size() - prefills_];
            const auto extra = (remaining_ - prefills_) * weight;
            limit = 1 + extra / weight_sum_ + std::size_t(extra % weight_sum_ != 0);
            weight_sum_ -= weight;
        }
        --prefills_;
    }
    const auto count = phase == SchedulePhase::Decode
                           ? std::size_t(1)
                           : std::min({unprefilled_tokens, chunk_, limit});
    remaining_ -= count;
    return count;
}
} // namespace miniprefix
