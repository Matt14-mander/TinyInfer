#pragma once

#include "tinyinfer/backend/cpu/thread_pool.h"

#include <array>
#include <cstdint>
#include <memory>

namespace tinyinfer::cpu {

enum class Projection : std::size_t { Query, Key, Value, Output, Up, Gate, Down, Head, Count };
using DecodeTeams = std::array<std::size_t, static_cast<std::size_t>(Projection::Count)>;

// One calibration per scheduler, reusable across contexts on the same pool.
// No model pages are touched. Times are wall-clock nanoseconds.
class ProjectionScheduler {
public:
    // GapOnly retains the P10.7.2 policy for controlled comparisons.
    enum class Policy { Measured, GapOnly };
    struct Sample {
        std::size_t team;
        double dispatch_ns;
        double short_gap_ns = 0, long_gap_ns = 0;
        double gemv_ns = 0, gemv_upper_ns = 0;
    };
    struct Calibration {
        double ns_per_byte = 0;
        std::vector<Sample> samples;
        double serial_gemv_ns = 0;
        Policy policy = Policy::Measured;
    };

    struct Decisions {
        DecodeTeams separate{}, joint{};
        void prefer_common_team(const Calibration& costs, const DecodeTeams& bytes,
                                const DecodeTeams& tiles) noexcept;
        DecodeTeams resolve(const DecodeTeams& manual, bool combine) const noexcept;
    };

    explicit ProjectionScheduler(std::shared_ptr<ThreadPool> pool,
                                 Policy policy = Policy::Measured);
    const std::shared_ptr<ThreadPool>& pool() const noexcept { return pool_; }
    const Calibration& calibration() const noexcept { return calibration_; }

    // Per-layer packed bytes and output tile counts in Projection order.
    Decisions plan(const DecodeTeams& bytes, const DecodeTeams& tiles) const noexcept;

    // Single-row quantized GEMV. Use plan() for joint projections so
    // total work and the largest member's thread cap stay distinct.
    std::size_t team(std::size_t packed_bytes, std::size_t tiles) const noexcept;
    // Fraction of the tile range assigned to the busiest worker.
    static double busiest(std::size_t tiles, std::size_t team) noexcept;
    static std::size_t select(const Calibration& costs, std::size_t packed_bytes,
                              std::size_t tiles, std::size_t cap = SIZE_MAX) noexcept;

private:
    std::shared_ptr<ThreadPool> pool_;
    Calibration calibration_;
};

} // namespace tinyinfer::cpu
