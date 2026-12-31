#include "tinyinfer/backend/cpu/projection_scheduler.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tinyinfer::cpu {
namespace {
using Clock = std::chrono::steady_clock;

template <class F, class Prepare> double median_ns(F run, Prepare prepare) {
    std::array<double, 7> times{};
    run();
    for (auto& ns : times) {
        prepare();
        const auto start = Clock::now();
        run();
        ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return std::max(1.0, times[times.size() / 2]);
}
} // namespace

ProjectionScheduler::ProjectionScheduler(std::shared_ptr<ThreadPool> pool,
                                         Policy policy,
                                         std::chrono::microseconds budget)
    : pool_(std::move(pool)) {
    if (!pool_)
        throw std::invalid_argument("projection calibration requires a pool");
    calibration_.policy = policy;
    if (pool_->size() == 1)
        return;

    if (policy == Policy::Stable) {
        const auto start = Clock::now();
        const auto remaining =
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::time_point::max() - start);
        calibrate(start + std::clamp(budget, std::chrono::microseconds::zero(), remaining));
        return;
    }

    // A small K4 GEMV measures the active SIMD kernel without faulting real
    // weights into memory or using a request's activation/KV workspace.
    constexpr int k = 256, n = 512;
    Tensor weights({k, n}), input({1, k}), out({1, n});
    std::fill_n(weights.data<float>(), k * n, 0.25f);
    std::fill_n(input.data<float>(), k, 0.5f);
    PackedMatMulRhs packed(weights, false, WeightLayout::Int4K4, 64);
    W8A8Workspace scratch(1, k, 64);
    scratch.quantize(input);
    auto gemv = [&] { scratch.project(packed, out); };
    calibration_.ns_per_byte = median_ns(gemv, [] {}) / packed.size_bytes();

    // A short gap can leave all participants spinning. Also sample a
    // longer gap (beyond the usual 40 us spin cap) to account for wakeups.
    // Include both dispatch and join, without altering the pool profiler.
    const auto limit = std::min<std::size_t>(16, pool_->size());
    for (std::size_t t = 2;; t = std::min(2 * t, limit)) {
        auto dispatch = [&] { pool_->parallel_for(t, [](auto, auto) {}, t); };
        const auto warm = median_ns(dispatch, [&] {
            gemv();
            gemv();
        });
        const auto idle = median_ns(dispatch, [&] {
            const auto until = Clock::now() + std::chrono::microseconds(64);
            do {
                gemv();
            } while (Clock::now() < until);
        });
        calibration_.samples.push_back({t, (warm + idle) / 2, warm, idle});
        if (t == limit)
            break;
    }
    if (policy == Policy::GapOnly)
        return;

    // Nine 64-column tiles expose the partial final wave hidden by the
    // power-of-two microkernel. Time the actual K4 kernel, including join.
    constexpr int depth = 512, width = 576;
    Tensor matrix({depth, width}), x({1, depth}), y({1, width}), reference({1, width});
    auto* w = matrix.data<float>();
    for (int i = 0; i < depth * width; ++i)
        w[i] = (i % 31 - 15) * 0.0625f;
    for (int i = 0; i < depth; ++i)
        x.data<float>()[i] = (i % 17 - 8) * 0.125f;
    PackedMatMulRhs rhs(matrix, false, WeightLayout::Int4K4, 64);
    W8A8Workspace probe(1, depth, 64);
    probe.quantize(x);
    calibration_.serial_gemv_ns = median_ns([&] { probe.project(rhs, reference); }, [] {});
    for (auto& sample : calibration_.samples) {
        if (sample.team > width / 64)
            continue;
        auto project = [&] { probe.project(rhs, y, pool_.get(), sample.team); };
        project();
        std::array<double, 7> times{};
        for (auto& ns : times) {
            gemv();
            const auto start = Clock::now();
            project();
            ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
            if (std::memcmp(reference.data(), y.data(), y.size_bytes()))
                throw std::runtime_error("parallel GEMV probe mismatch");
        }
        std::sort(times.begin(), times.end());
        sample.gemv_ns = times[3];
        sample.gemv_upper_ns = times[5];
    }
}

// A soft deadline: never abandon an in-flight pool job or publish partial samples.
void ProjectionScheduler::calibrate(Clock::time_point deadline) {
    auto& c = calibration_;
    auto expired = [&] { return c.expired = Clock::now() >= deadline; };
    if (expired())
        return;
    const auto limit = std::min<std::size_t>(16, pool_->size());
    // Sample dispatch before the layer probes so a slow pool can still
    // parallelize streaming projections with a complete dispatch sample.
    for (std::size_t t = 2;; t = std::min(2 * t, limit)) {
        std::array<double, 5> times{};
        for (auto& ns : times) {
            if (expired())
                return;
            auto start = Clock::now();
            pool_->parallel_for(t, [](auto, auto) {}, t);
            ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        c.samples.push_back({t, times[3], times[2], times[4]});
        if (t == limit)
            break;
    }

    // Construct synthetic G64 K4 panels directly. Quantizing FP32 weights
    // would dominate startup and depends on the conversion kernel.
    auto packed = [](int k, int n, unsigned char pattern) {
        PackedMatMulRhs w;
        w.inner_ = k;
        w.columns_ = n;
        w.group_size_ = 64;
        w.layout_ = WeightLayout::Int4K4;
        w.preinterleaved_ = true;
        w.nibbles_.assign(k * n / 2, pattern);
        w.scales_.assign(k * n / 64, 0.0625f);
        return w;
    };
    auto probe = [&](Profile& profile, int k, int n, int side, int count) {
        if (expired())
            return;
        auto a = packed(k, n, 0x35);
        auto b = packed(k, side, 0x24);
        auto d = packed(k, count == 3 ? side : 0, 0x61);
        Tensor x({1, k}), y({1, n}), z({1, std::max(side, 1)}), v({1, std::max(side, 1)});
        for (int i = 0; i < k; ++i)
            x.data<float>()[i] = (i % 17 - 8) * 0.125f;
        W8A8Workspace scratch(1, k, 64);
        scratch.quantize(x);
        auto run = [&](std::size_t t) {
            if (count == 3)
                scratch.project_joint({{a, y, t}, {b, z, t}, {d, v, t}}, *pool_);
            else if (count == 2)
                scratch.project_joint({{a, y, t}, {b, z, t}}, *pool_);
            else
                scratch.project(a, y, pool_.get(), t);
        };
        if (expired())
            return;
        run(1);
        auto snapshot = [](Tensor& out) {
            return std::vector<float>(out.data<float>(), out.data<float>() + out.numel());
        };
        const auto ry = snapshot(y);
        const auto rz = count >= 2 ? snapshot(z) : std::vector<float>{};
        const auto rv = count == 3 ? snapshot(v) : std::vector<float>{};
        auto measure = [&](std::size_t t, Sample& result) {
            std::array<double, 9> times{};
            for (std::size_t i = 0; i < times.size(); ++i) {
                if (expired())
                    return false;
                // A layer interposes serial work between submissions. Include
                // two wakeups beyond the usual 40 us spin window in the
                // upper order statistic, excluding preparation from timing.
                if (t > 1 && (i == 3 || i == 7)) {
                    const auto until =
                        std::min(deadline, Clock::now() + std::chrono::microseconds(48));
                    do {
                        run(1);
                    } while (Clock::now() < until);
                    if (expired())
                        return false;
                }
                const auto start = Clock::now();
                run(t);
                times[i] = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
                if (std::memcmp(ry.data(), y.data(), y.size_bytes()) ||
                    (count >= 2 && std::memcmp(rz.data(), z.data(), z.size_bytes())) ||
                    (count == 3 && std::memcmp(rv.data(), v.data(), v.size_bytes())))
                    throw std::runtime_error("projection calibration mismatch");
            }
            std::sort(times.begin(), times.end());
            result = {t, 0, 0, 0, times[4], times[7]};
            return true;
        };
        Sample serial{};
        if (!measure(1, serial))
            return;
        profile.tiles = (n + (count - 1) * side) / 64;
        profile.serial_ns = serial.gemv_ns;
        if (!c.ns_per_byte)
            c.ns_per_byte = profile.serial_ns / a.size_bytes();
        for (const auto& dispatch : c.samples) {
            if (dispatch.team > 8)
                break;
            Sample result{};
            if (!measure(dispatch.team, result))
                return;
            profile.timings.push_back(result);
            if (result.gemv_ns >= profile.serial_ns)
                break;
        }
    };
    probe(c.square, 576, 576, 0, 1);
    probe(c.qkv, 576, 576, 192, 3);
    probe(c.down, 1536, 576, 0, 1);
    probe(c.gate_up, 576, 1536, 1536, 2);
    expired();
}

double ProjectionScheduler::busiest(std::size_t tiles, std::size_t team) noexcept {
    if (!tiles || !team)
        return 1.0;
    return static_cast<double>(1 + (tiles - 1) / team) / tiles;
}

std::size_t ProjectionScheduler::select(const Calibration& costs,
                                        std::size_t bytes,
                                        std::size_t tiles,
                                        std::size_t cap,
                                        const Profile* joint) noexcept {
    if (!bytes || tiles < 2 || !(costs.ns_per_byte > 0))
        return 1;
    if (costs.policy == Policy::Stable && bytes < 2 * 1024 * 1024) {
        const auto& p = joint ? *joint : (bytes / tiles > 32 * 1024 ? costs.down : costs.square);
        if (!p.tiles || !(p.serial_ns > 0))
            return 1;
        double best = 1;
        std::size_t selected = 1;
        for (const auto& s : p.timings) {
            const auto t = s.team;
            if (t < 2 || t > tiles || t > cap || bytes / t < 128 * 1024 ||
                !(s.gemv_ns > 0 && s.gemv_upper_ns >= s.gemv_ns &&
                  s.gemv_upper_ns <= 3 * s.gemv_ns && s.gemv_upper_ns <= 2 * p.serial_ns))
                break;
            // Penalize jitter and require extra headroom for larger teams
            // which can be fast while spinning but costly after a gap.
            // Two of nine submissions include an idle gap. Charge the
            // tail premium in that proportion, even on a fast warm pool.
            const double risk = s.gemv_ns + (2. / 9) * (s.gemv_upper_ns - s.gemv_ns);
            const double ratio =
                risk / p.serial_ns * std::sqrt(busiest(tiles, t) / busiest(p.tiles, t));
            if (!(ratio < best * (t > 2 ? 0.55 : 0.90)))
                break;
            best = ratio;
            selected = t;
        }
        return selected;
    }
    const double serial = bytes * costs.ns_per_byte;
    double best = serial;
    std::size_t selected = 1;
    for (const auto& sample : costs.samples) {
        const auto t = sample.team;
        if (t < 2 || t > tiles || t > cap || bytes / t < 128 * 1024)
            continue;
        double estimate = serial / std::sqrt(static_cast<double>(t)) + sample.dispatch_ns;
        if (costs.policy != Policy::GapOnly) {
            // For wide streaming matrices a small, cache-resident probe
            // cannot bound bandwidth. Keep the dispatch model there.
            const double share = busiest(tiles, t);
            estimate = serial * std::sqrt(share) + sample.dispatch_ns;
            if (bytes < 2 * 1024 * 1024) {
                if (!(sample.gemv_ns > 0 && sample.gemv_upper_ns >= sample.gemv_ns &&
                      costs.serial_gemv_ns > 0))
                    continue;
                // The probe already includes synchronization. Use it as a
                // lower bound on cost, not another additive dispatch charge.
                const double ratio = sample.gemv_upper_ns / costs.serial_gemv_ns;
                if (ratio >= 0.95)
                    continue;
                const double measured = serial * ratio * std::sqrt(share / busiest(9, t));
                estimate = std::max(measured, serial * share + sample.dispatch_ns);
            }
        }
        if (estimate < best * 0.90) {
            best = estimate;
            selected = t;
        }
    }
    return selected;
}

std::size_t ProjectionScheduler::team(std::size_t bytes, std::size_t tiles) const noexcept {
    return select(calibration_, bytes, tiles);
}

ProjectionScheduler::Decisions ProjectionScheduler::plan(const DecodeTeams& bytes,
                                                         const DecodeTeams& tiles) const noexcept {
    Decisions result;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        result.separate[i] = this->team(bytes[i], tiles[i]);
    result.joint = result.separate;
    auto combine = [&](Projection first, Projection last) {
        const auto begin = static_cast<std::size_t>(first);
        const auto end = static_cast<std::size_t>(last) + 1;
        std::size_t size = 0, cap = 0, total = 0;
        for (auto i = begin; i < end; ++i) {
            size += bytes[i];
            total += tiles[i];
            cap = std::max(cap, tiles[i]);
        }
        const auto team =
            select(calibration_,
                   size,
                   calibration_.policy == Policy::GapOnly ? cap : total,
                   cap,
                   first == Projection::Query ? &calibration_.qkv : &calibration_.gate_up);
        for (auto i = begin; i < end; ++i)
            result.joint[i] = team;
    };
    combine(Projection::Query, Projection::Value);
    if (tiles[static_cast<std::size_t>(Projection::Gate)]) {
        combine(Projection::Up, Projection::Gate);
        if (calibration_.policy == Policy::GapOnly)
            result.prefer_common_team(calibration_, bytes, tiles);
    }
    return result;
}

void ProjectionScheduler::Decisions::prefer_common_team(const Calibration& costs,
                                                        const DecodeTeams& bytes,
                                                        const DecodeTeams& tiles) noexcept {
    // Short-gap dispatch is predictive only if the stack can keep the
    // entire participating team active. Test the widest team common to
    // all four layer groups. Never apply this discount to the isolated head.
    const auto cap = std::min({std::max({tiles[0], tiles[1], tiles[2]}),
                               tiles[3],
                               std::max(tiles[4], tiles[5]),
                               tiles[6]});
    const Sample* common = nullptr;
    for (const auto& sample : costs.samples)
        if (sample.team <= cap && (!common || common->team < sample.team))
            common = &sample;
    if (!common || common->team < 2 || common->short_gap_ns <= 0)
        return;
    const auto n = common->team;
    const double parallel = std::sqrt(static_cast<double>(n));
    // Require headroom even on the smallest group. Parked workers and
    // tile imbalance can erase a marginal gain across a chain of calls.
    for (auto size : {bytes[0] + bytes[1] + bytes[2], bytes[3], bytes[4] + bytes[5], bytes[6]}) {
        const double serial = size * costs.ns_per_byte;
        if (size / n < 16 * 1024 || serial / parallel + common->short_gap_ns > 0.6 * serial)
            return;
    }
    std::fill(joint.begin(), joint.begin() + static_cast<std::size_t>(Projection::Head), n);
}

DecodeTeams ProjectionScheduler::Decisions::resolve_batch(const DecodeTeams& manual,
                                                          bool combine,
                                                          std::size_t rows,
                                                          std::size_t workers,
                                                          const DecodeTeams& macs,
                                                          const DecodeTeams& tiles) const noexcept {
    // Small batches already benefit from the register tile. Additional
    // wakeups cost more than the remaining per-layer parallel work.
    if (rows <= 4 || workers <= 1)
        return resolve(manual, combine);
    auto adjusted = *this;
    auto& teams = combine ? adjusted.joint : adjusted.separate;
    // Keep the calibrated GEMV team as a floor. Charge roughly one million
    // integer MACs per additional worker. Bound the boost on large pools.
    constexpr std::size_t grain = 1024 * 1024;
    const auto per_row = 1 + (grain - 1) / rows;
    for (std::size_t i = 0; i < teams.size();) {
        auto end = i + 1;
        if (combine && i == static_cast<std::size_t>(Projection::Query))
            end += 2;
        if (combine && i == static_cast<std::size_t>(Projection::Up))
            ++end;
        std::size_t work = 0, cap = 0, total = 0;
        for (auto j = i; j < end; ++j) {
            work += macs[j];
            cap = std::max(cap, tiles[j]);
            total += tiles[j];
        }
        // Do not add dispatches to small groups. In particular B=4 QKV
        // and Down do not amortize waking the pool on SmolLM2.
        const auto threshold = 1 + (4 * grain - 1) / rows;
        auto team = work < threshold ? 1 : std::min({workers, cap, std::size_t{8}, work / per_row});
        // Drop workers that do not reduce the busiest worker's tile count.
        if (team > 1) {
            const auto peak = 1 + (total - 1) / team;
            team = 1 + (total - 1) / peak;
        }
        for (; i < end; ++i)
            teams[i] = std::max(teams[i], team);
    }
    return adjusted.resolve(manual, combine);
}

DecodeTeams ProjectionScheduler::Decisions::resolve(const DecodeTeams& manual,
                                                    bool combine) const noexcept {
    auto result = manual;
    const auto& cached = combine ? joint : separate;
    for (std::size_t i = 0; i < manual.size(); ++i)
        if (!manual[i])
            result[i] = cached[i];
    if (!combine)
        return result;
    // Suppress auto siblings when the caller specifies a joint team.
    auto override_group = [&](Projection first, Projection last) {
        const auto begin = static_cast<std::size_t>(first);
        const auto end = static_cast<std::size_t>(last) + 1;
        for (auto i = begin; i < end; ++i) {
            if (!manual[i])
                continue;
            for (auto j = begin; j < end; ++j)
                result[j] = std::max<std::size_t>(1, manual[j]);
            break;
        }
    };
    override_group(Projection::Query, Projection::Value);
    override_group(Projection::Up, Projection::Gate);
    return result;
}

} // namespace tinyinfer::cpu
