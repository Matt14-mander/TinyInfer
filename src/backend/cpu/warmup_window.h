#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include <algorithm>
#include <cmath>

namespace tinyinfer::cpu::detail {

// Only the leading context records observations. A single late group grows
// lookahead, but a single fast group should not immediately shrink it again.
class WarmupWindow {
public:
    explicit WarmupWindow(bool adaptive) : adaptive_(adaptive) {}

    void observe(bool stalled, WarmupStats& stats) {
        if (!adaptive_)
            return;
        if (stalled) {
            hits_ = 0;
            stats.window = std::min<std::size_t>(6, stats.window + 1);
        } else if (++hits_ == 3) {
            hits_ = 0;
            if (stats.window > 1)
                --stats.window;
        }
        stats.peak_window = std::max(stats.peak_window, stats.window);
    }

private:
    const bool adaptive_;
    unsigned hits_ = 0;
};

// A two-group floor keeps both workers supplied. Reserve 25% slack for
// scheduling and hint latency. Lower the target gradually to avoid churn.
class CostWindow {
public:
    void observe(std::uint64_t compute, std::uint64_t check, WarmupStats& stats) {
        compute = std::max<std::uint64_t>(1, compute);
        check = std::max<std::uint64_t>(1, check);
        const double alpha = stats.samples ? 0.25 : 1.0;
        compute_ += alpha * (static_cast<double>(compute) - compute_);
        check_ += alpha * (static_cast<double>(check) - check_);
        const auto target =
            static_cast<std::size_t>(std::clamp(std::ceil(1.25 * check_ / compute_), 2.0, 6.0));
        if (target > stats.window)
            stats.window = target;
        else if (target < stats.window)
            --stats.window;
        stats.peak_window = std::max(stats.window, stats.peak_window);
        stats.compute_ns += compute;
        stats.check_ns += check;
        stats.window_sum += stats.window;
        ++stats.samples;
    }

private:
    double compute_ = 0, check_ = 0;
};

} // namespace tinyinfer::cpu::detail
