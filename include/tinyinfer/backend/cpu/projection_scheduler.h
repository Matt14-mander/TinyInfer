#pragma once

#include "tinyinfer/backend/cpu/thread_pool.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace tinyinfer::cpu {

enum class Projection : std::size_t { Query, Key, Value, Output, Up, Gate, Down, Head, Count };
using DecodeTeams = std::array<std::size_t, static_cast<std::size_t>(Projection::Count)>;

// One calibration per scheduler, reusable across contexts on the same pool.
// No model pages are touched. Times are wall-clock nanoseconds.
class ProjectionScheduler {
public:
    // GapOnly retains the P10.7.2 policy for controlled comparisons.
    enum class Policy { Measured, GapOnly, Stable };
    struct Sample {
        std::size_t team;
        double dispatch_ns;
        double short_gap_ns = 0, long_gap_ns = 0;
        double gemv_ns = 0, gemv_upper_ns = 0;
    };
    struct Profile {
        std::size_t tiles = 0;
        double serial_ns = 0;
        std::vector<Sample> timings;
    };
    struct Calibration {
        double ns_per_byte = 0;
        std::vector<Sample> samples;
        double serial_gemv_ns = 0;
        Policy policy = Policy::Measured;
        Profile square{}, qkv{}, gate_up{}, down{};
        bool expired = false;
    };

    struct Decisions {
        DecodeTeams separate{}, joint{};
        void prefer_common_team(const Calibration& costs,
                                const DecodeTeams& bytes,
                                const DecodeTeams& tiles) noexcept;
        DecodeTeams resolve(const DecodeTeams& manual, bool combine) const noexcept;
        // W8A8 only. macs is K*N per input row, tiles is ceil(N/64).
        DecodeTeams resolve_batch(const DecodeTeams& manual,
                                  bool combine,
                                  std::size_t rows,
                                  std::size_t workers,
                                  const DecodeTeams& macs,
                                  const DecodeTeams& tiles) const noexcept;
    };

    // Stable opts into multi-shape calibration with a soft deadline.
    // Measured and GapOnly retain their original unbudgeted probes.
    explicit ProjectionScheduler(std::shared_ptr<ThreadPool> pool,
                                 Policy policy = Policy::Measured,
                                 std::chrono::microseconds budget = std::chrono::milliseconds(10));
    const std::shared_ptr<ThreadPool>& pool() const noexcept {
        return pool_;
    }
    const Calibration& calibration() const noexcept {
        return calibration_;
    }

    // Per-layer packed bytes and output tile counts in Projection order.
    Decisions plan(const DecodeTeams& bytes, const DecodeTeams& tiles) const noexcept;

    // Single-row quantized GEMV. Use plan() for joint projections so
    // total work and the largest member's thread cap stay distinct.
    std::size_t team(std::size_t packed_bytes, std::size_t tiles) const noexcept;
    // Fraction of the tile range assigned to the busiest worker.
    static double busiest(std::size_t tiles, std::size_t team) noexcept;
    static std::size_t select(const Calibration& costs,
                              std::size_t packed_bytes,
                              std::size_t tiles,
                              std::size_t cap = SIZE_MAX,
                              const Profile* joint = nullptr) noexcept;

private:
    void calibrate(std::chrono::steady_clock::time_point deadline);
    std::shared_ptr<ThreadPool> pool_;
    Calibration calibration_;
};

} // namespace tinyinfer::cpu
