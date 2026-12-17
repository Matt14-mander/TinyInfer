#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tinyinfer::cpu::detail {

// Owned by one worker (or the serialized submitter). Times are microseconds.
// Clip late samples so that a single preemption cannot suppress the next burst.
class SpinHistory {
public:
    void observe(std::uint64_t wait, unsigned cap) noexcept {
        const auto sample = std::min<std::uint64_t>(wait, 4ULL * cap);
        average_ = (3 * average_ + sample + 2) / 4;
    }

    unsigned budget(unsigned cap, std::size_t team, std::uint64_t gap, bool repeated = false) const noexcept {
        if (!cap || team < 2 || gap >= 4ULL * cap) return 0;
        // Large teams need time for the last member to arrive. Do not
        // compound the size discount in a dense burst of the same team.
        if (team > 8 && repeated && gap < cap / 4 && average_ < 2ULL * cap) return cap;
        // Discount large fan-out. Keep headroom for jitter when waits fit
        // within the spin window, then back off on repeatedly late arrivals.
        std::uint64_t limit = cap;
        if (team > 12) limit /= 2;
        else if (team > 8) limit = limit * 3 / 4;
        if (gap >= cap) limit /= 2;
        if (average_ >= 2ULL * cap) limit /= 4;
        else if (average_ > cap) limit = limit * 3 / 4;
        else if (average_ < cap / 8) limit = limit * 3 / 4;
        return static_cast<unsigned>(limit);
    }

private:
    std::uint64_t average_ = 0;
};

} // namespace tinyinfer::cpu::detail
