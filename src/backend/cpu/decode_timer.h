#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"
#include <chrono>

namespace tinyinfer::cpu {

namespace decode_detail {
// Consecutive boundaries avoid two clock reads per stage. No clock reads when disabled.
class StageTimer {
    using Clock = std::chrono::steady_clock;
    DecodeProfile* profile_;
    Clock::time_point last_;

public:
    explicit StageTimer(DecodeProfile* profile) : profile_(profile) {
        if (profile_)
            last_ = Clock::now();
    }
    void redirect(DecodeProfile* profile) noexcept {
        profile_ = profile;
    }
    void finish(std::uint64_t DecodeProfile::*field) {
        if (!profile_)
            return;
        const auto now = Clock::now();
        profile_->*field +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count();
        last_ = now;
    }
};
} // namespace decode_detail

} // namespace tinyinfer::cpu
