#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int32_t>;
using Outputs = std::vector<tinyinfer::Tensor>;
using Groups = std::array<std::size_t, 5>;
constexpr const char* names[] = {"qkv", "o", "gate_up", "down", "head"};
constexpr std::size_t teams[] = {1, 2, 4, 6, 8, 9, 12, 16};
constexpr Groups baseline{6, 6, 9, 9, 16};
constexpr Groups serial{1, 1, 1, 1, 1};

DecodeTeams expand(Groups g) {
    return {g[0], g[0], g[0], g[1], g[2], g[2], g[3], g[4]};
}

void equal(const tinyinfer::Tensor& a, const tinyinfer::Tensor& b) {
    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
        throw std::runtime_error("logits differ");
}

Outputs reference(DecodeContext& ctx, const Tokens& ids, int steps) {
    ctx.reset();
    ctx.set_decode_teams(expand(serial));
    ctx.enable_joint_decode(false);
    Outputs result;
    result.emplace_back(ctx.prefill(Tokens(ids.begin(), ids.begin() + 32)));
    for (int i = 0; i < steps; ++i)
        result.emplace_back(ctx.decode(ids[32 + i]));
    ctx.enable_joint_decode(true);
    return result;
}

void prepare(DecodeContext& ctx, const Tokens& ids, const Outputs& ref, Groups g) {
    ctx.reset();
    ctx.set_decode_teams(expand(g));
    equal(ctx.prefill(Tokens(ids.begin(), ids.begin() + 32)), ref.front());
}

void scan(const MpfxDecoder& model, DecodeContext& ctx, ThreadPool& pool, const Tokens& ids) {
    const auto& c = model.config;
    auto tiles = [](int n) { return (static_cast<std::size_t>(n) + 63) / 64; };
    const Groups caps{tiles(c.hidden),
                      tiles(c.hidden),
                      tiles(c.intermediate),
                      tiles(c.hidden),
                      tiles(c.vocabulary)};
    const auto b = model.plan.projection_bytes();
    const Groups bytes{b[0] + b[1] + b[2], b[3], b[4] + b[5], b[6], b[7]};
    const auto layers = static_cast<std::size_t>(c.layers);
    constexpr int steps = 8;
    const auto ref = reference(ctx, ids, steps);
    std::cout << "round,slot,requested,group,actual,bytes,calls,ns,dispatch_ns,steps\n";
    for (int round = 0; round < 8; ++round) {
        for (int slot = 0; slot < 8; ++slot) {
            const auto n = teams[(round + slot * 3) % 8];
            Groups g{};
            g.fill(n);
            Groups elapsed{}, latency{}, actual{};
            for (std::size_t k = 0; k < 5; ++k)
                actual[k] = std::min(caps[k], n);
            // Do not charge worker timestamps to the projection timer.
            for (int pass = 0; pass < 2; ++pass) {
                const bool trace = (pass + round) % 2;
                prepare(ctx, ids, ref, g);
                const auto expected = n == 1 ? 0 : steps * (4 * layers + 1);
                if (trace)
                    pool.begin_dispatch_profile(expected);
                Outputs outputs;
                outputs.reserve(steps);
                for (int i = 0; i < steps; ++i) {
                    DecodeProfile p;
                    outputs.emplace_back(ctx.decode(ids[32 + i], trace ? nullptr : &p));
                    if (!trace) {
                        if (p.joint_groups != 2 * layers)
                            throw std::runtime_error("missing joint projections");
                        elapsed[0] += p.joint_qkv_ns;
                        elapsed[1] += p.projection_ns[static_cast<std::size_t>(Projection::Output)];
                        elapsed[2] += p.joint_up_gate_ns;
                        elapsed[3] += p.projection_ns[static_cast<std::size_t>(Projection::Down)];
                        elapsed[4] += p.projection_ns[static_cast<std::size_t>(Projection::Head)];
                    }
                }
                if (trace) {
                    std::vector<ThreadPool::DispatchSample> events;
                    const auto totals = pool.end_dispatch_profile(&events);
                    if (events.size() != expected || totals.submissions != expected)
                        throw std::runtime_error("unexpected dispatch count");
                    // Each layer dispatches QKV, O, Gate/Up and Down, then one head per token.
                    for (std::size_t i = 0; i < events.size(); ++i) {
                        const auto index = i % (4 * layers + 1);
                        const auto k = index == 4 * layers ? 4 : index % 4;
                        if (events[i].team != actual[k])
                            throw std::runtime_error("unexpected team");
                        latency[k] += events[i].last_worker_ns;
                    }
                }
                for (int i = 0; i < steps; ++i)
                    equal(outputs[i], ref[i + 1]);
            }
            for (int k = 0; k < 5; ++k)
                std::cout << round << ',' << slot << ',' << n << ',' << names[k] << ',' << actual[k]
                          << ',' << bytes[k] << ',' << steps * (k == 4 ? 1 : layers) << ','
                          << elapsed[k] << ',' << latency[k] << ',' << steps << '\n';
        }
    }
}

// The two online policies calibrate the same pool in alternating order.
// Rotate execution slots and direct predecessors independently of that order.
void compare_probe(DecodeContext& ctx,
                   const std::vector<Tokens>& texts,
                   Groups offline,
                   bool stable) {
    using Policy = ProjectionScheduler::Policy;
    const char* labels[] = {
        "baseline", "offline", stable ? "measured" : "gap", stable ? "stable" : "measured"};
    const int offsets[] = {0, 1, 3, 2};
    for (int trial = 0; trial < 12; ++trial) {
        const auto& ids = texts.at(trial + 1);
        auto pool = std::make_shared<ThreadPool>(
            16, ThreadPolicy::Hybrid, CoreAffinity::Unbound, 40, SpinPolicy::Adaptive);
        ctx.reset();
        ctx.set_thread_pool(pool);
        ctx.enable_joint_decode();
        ctx.set_decode_teams({});
        std::shared_ptr<ProjectionScheduler> schedulers[4];
        for (int j = 0; j < 2; ++j) {
            const int m = 2 + ((trial / 2 + j) % 2);
            const auto start = Clock::now();
            schedulers[m] = std::make_shared<ProjectionScheduler>(
                pool,
                stable ? (m == 2 ? Policy::Measured : Policy::Stable)
                       : (m == 2 ? Policy::GapOnly : Policy::Measured));
            const auto ready = Clock::now();
            ctx.set_projection_scheduler(schedulers[m]);
            const auto bound = Clock::now();
            const auto& costs = schedulers[m]->calibration();
            const auto& teams = ctx.decode_teams();
            std::cout
                << "calibration," << trial << ',' << j << ',' << labels[m] << ','
                << std::chrono::duration_cast<std::chrono::nanoseconds>(ready - start).count()
                << ','
                << std::chrono::duration_cast<std::chrono::nanoseconds>(bound - ready).count();
            if (stable) {
                std::cout << ',' << costs.expired;
                for (auto* p : {&costs.square, &costs.qkv, &costs.down, &costs.gate_up}) {
                    std::cout << ',' << p->serial_ns;
                    for (std::size_t i = 0; i < 3; ++i) {
                        if (i < p->timings.size())
                            std::cout << ',' << p->timings[i].gemv_ns << ','
                                      << p->timings[i].gemv_upper_ns;
                        else
                            std::cout << ",0,0";
                    }
                }
            } else {
                std::cout << ',' << costs.serial_gemv_ns;
                for (const auto& sample : costs.samples)
                    std::cout << ',' << sample.dispatch_ns << ',' << sample.gemv_ns << ','
                              << sample.gemv_upper_ns;
            }
            for (auto index : {0, 3, 4, 6, 7})
                std::cout << ',' << teams[index];
            std::cout << '\n';
        }
        ctx.set_projection_scheduler(nullptr);
        const auto ref = reference(ctx, ids, 64);
        for (int slot = 0; slot < 4; ++slot) {
            const auto mode = (trial + offsets[slot]) % 4;
            ctx.set_projection_scheduler(schedulers[mode]);
            prepare(ctx, ids, ref, mode == 0 ? baseline : mode == 1 ? offline : Groups{});
            Outputs outputs;
            outputs.reserve(64);
            std::uint64_t times[64];
            for (int i = 0; i < 64; ++i) {
                const auto start = Clock::now();
                outputs.emplace_back(ctx.decode(ids[32 + i]));
                times[i] =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                        .count();
            }
            for (int i = 0; i < 64; ++i) {
                equal(outputs[i], ref[i + 1]);
                std::cout << "decode," << trial << ',' << slot << ',' << labels[mode] << ',' << i
                          << ',' << times[i] << ',' << ref[i + 1].numel() << '\n';
            }
        }
    }
}

void compare(DecodeContext& ctx,
             const std::vector<Tokens>& texts,
             Groups candidate,
             bool automatic) {
    const Groups variants[] = {baseline, automatic ? Groups{} : serial, candidate};
    const char* labels[] = {"baseline", automatic ? "auto" : "serial", "selected"};
    int order[] = {0, 1, 2};
    int trial = 0;
    std::cout << "trial,slot,mode,step,ns,identical_logits\n";
    do {
        if (automatic) {
            // Each trial starts with a fresh pool. All variants share the pool
            // and model, but only the zero-override variant uses the cache.
            auto pool = std::make_shared<ThreadPool>(
                16, ThreadPolicy::Hybrid, CoreAffinity::Unbound, 40, SpinPolicy::Adaptive);
            ctx.reset();
            ctx.set_thread_pool(pool);
            ctx.enable_joint_decode();
            ctx.set_decode_teams({});
            const auto start = Clock::now();
            auto scheduler =
                std::make_shared<ProjectionScheduler>(pool, ProjectionScheduler::Policy::GapOnly);
            const auto calibrated = Clock::now();
            ctx.set_projection_scheduler(scheduler);
            const auto planned = Clock::now();
            const auto& c = scheduler->calibration();
            const auto& teams = ctx.decode_teams();
            std::cout
                << "calibration," << trial << ','
                << std::chrono::duration_cast<std::chrono::nanoseconds>(calibrated - start).count()
                << ','
                << std::chrono::duration_cast<std::chrono::nanoseconds>(planned - calibrated)
                       .count()
                << ',' << c.ns_per_byte;
            for (const auto& cost : c.samples)
                std::cout << ',' << cost.dispatch_ns;
            for (const auto& cost : c.samples)
                std::cout << ',' << cost.short_gap_ns << ',' << cost.long_gap_ns;
            for (int index : {0, 3, 4, 6, 7})
                std::cout << ',' << teams[index];
            std::cout << '\n';
        }
        const auto& ids = texts.at(trial + 1);
        const auto ref = reference(ctx, ids, 64);
        for (int slot = 0; slot < 3; ++slot) {
            const int mode = order[slot];
            prepare(ctx, ids, ref, variants[mode]);
            Outputs outputs;
            outputs.reserve(64);
            std::uint64_t times[64];
            for (int i = 0; i < 64; ++i) {
                const auto start = Clock::now();
                outputs.emplace_back(ctx.decode(ids[32 + i]));
                times[i] =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                        .count();
            }
            for (int i = 0; i < 64; ++i) {
                equal(outputs[i], ref[i + 1]);
                std::cout << trial << ',' << slot << ',' << labels[mode] << ',' << i << ','
                          << times[i] << ',' << ref[i + 1].numel() << '\n';
            }
        }
        ++trial;
    } while (std::next_permutation(order, order + 3));
}
} // namespace

int main(int argc, char** argv) try {
    const bool automatic = argc == 9 && std::string(argv[8]) == "--auto";
    const bool stable = argc == 9 && std::string(argv[8]) == "--stable";
    const bool probe = stable || (argc == 9 && std::string(argv[8]) == "--probe");
    if (argc != 3 && argc != 8 && !automatic && !probe)
        throw std::invalid_argument(
            "model.mpfq samples.txt [qkv o gate_up down head [--auto|--probe|--stable]]");
    std::ifstream file(argv[2]);
    std::vector<Tokens> texts;
    for (std::string line; std::getline(file, line);) {
        std::istringstream input(line);
        std::string kind, name;
        input >> kind >> name;
        if (kind != "text")
            continue;
        Tokens ids(96);
        for (auto& id : ids)
            if (!(input >> id))
                throw std::runtime_error("short input");
        texts.emplace_back(std::move(ids));
    }
    if (texts.size() < 7)
        throw std::runtime_error("need seven samples");
    auto model = map_segmented_mpfx(argv[1], 96, WeightLoading::AsyncFixed);
    auto ctx = model.plan.create_context();
    std::shared_ptr<ThreadPool> pool;
    if (!automatic && !probe) {
        pool = std::make_shared<ThreadPool>(
            16, ThreadPolicy::Hybrid, CoreAffinity::Unbound, 40, SpinPolicy::Adaptive);
        ctx.set_thread_pool(pool);
    }
    if (argc == 3)
        scan(model, ctx, *pool, texts.front());
    else {
        Groups candidate{};
        for (int i = 0; i < 5; ++i) {
            std::istringstream input(argv[3 + i]);
            if (!(input >> candidate[i]) || !input.eof() || !candidate[i] || candidate[i] > 16)
                throw std::invalid_argument("expected thread count 1..16");
        }
        if (probe)
            compare_probe(ctx, texts, candidate, stable);
        else
            compare(ctx, texts, candidate, automatic);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
