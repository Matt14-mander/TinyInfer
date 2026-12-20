#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include <algorithm>

namespace tinyinfer::cpu::detail {

// Only the leading context records observations. A single late group grows
// lookahead, but a single fast group should not immediately shrink it again.
class WarmupWindow {
public:
    explicit WarmupWindow(bool adaptive) : adaptive_(adaptive) {}

    void observe(bool stalled, WarmupStats& stats) {
        if (!adaptive_) return;
        if (stalled) {
            hits_ = 0;
            stats.window = std::min<std::size_t>(6, stats.window+1);
        } else if (++hits_ == 3) {
            hits_ = 0;
            if (stats.window > 1) --stats.window;
        }
        stats.peak_window = std::max(stats.peak_window, stats.window);
    }

private:
    const bool adaptive_;
    unsigned hits_ = 0;
};

} // namespace tinyinfer::cpu::detail
