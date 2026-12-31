#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using namespace tinyinfer;
using Clock = std::chrono::steady_clock;

template <class Fn> double time_ms(Fn fn) {
    const auto start = Clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
        throw std::runtime_error("thread scaling output mismatch");
}

struct Projection {
    Tensor input, output, reference;
    cpu::PackedMatMulRhs weights;

    static Tensor values(int m, int n) {
        Tensor t({m, n});
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.data<float>()[i] = (int(i % 37) - 18) / 31.f;
        return t;
    }
    Projection(int m, int n, bool generic = false)
        : input(values(m, 576)), output({m, n}), reference({m, n}), weights(values(576, n)),
          generic_gemm(generic) {
        run(reference, nullptr);
    }
    bool generic_gemm;
    void run(Tensor& y, cpu::ThreadPool* pool) {
        if (generic_gemm)
            cpu::matmul_packed_simd(input, weights, y, {}, pool);
        else if (input.shape()[0] == 1)
            cpu::gemv_packed_simd(input, weights, y, pool);
        else
            cpu::prefill_packed_simd(input, weights, y, true, pool);
    }
    double measure(cpu::ThreadPool* pool, int repeats) {
        const auto ms = time_ms([&] {
            for (int i = 0; i < repeats; ++i)
                run(output, pool);
        });
        check(output, reference);
        return ms / repeats;
    }
};

void compare_hybrid(const cpu::DecoderPlan& plan, const std::vector<std::int32_t>& ids) {
    using namespace cpu;
    struct Case {
        const char* name;
        std::shared_ptr<ThreadPool> pool;
    };
    std::vector<Case> cases;
    auto add = [&](const char* name,
                   unsigned count,
                   ThreadPolicy mode,
                   CoreAffinity affinity = CoreAffinity::Unbound) {
        const auto cpus = core_cpus(affinity);
        if (affinity != CoreAffinity::Unbound && cpus.size() < count)
            return;
        cases.push_back({name, std::make_shared<ThreadPool>(count, mode, affinity)});
        std::cerr << name;
        for (std::size_t i = 0; i < count && i < cpus.size(); ++i)
            std::cerr << ' ' << cpus[i];
        std::cerr << '\n';
    };
    add("adaptive16", 16, ThreadPolicy::Adaptive);
    add("fixed16", 16, ThreadPolicy::Fixed);
    add("hybrid16", 16, ThreadPolicy::Hybrid);
    add("p8", 8, ThreadPolicy::Hybrid, CoreAffinity::Performance);
    add("e8", 8, ThreadPolicy::Hybrid, CoreAffinity::Efficiency);
    add("mixed16", 16, ThreadPolicy::Hybrid, CoreAffinity::PerformanceFirst);
    std::cout << "prompt,trial,slot,policy,dispatch_us,idle_us,prefill_ms,decode_ms,bind_us\n";
    for (int length : {32, 64}) {
        const std::vector<std::int32_t> prompt(ids.begin(), ids.begin() + length);
        auto serial = plan.create_context();
        std::vector<Tensor> expected;
        expected.push_back(serial.prefill(prompt));
        for (int i = 0; i < 4; ++i)
            expected.push_back(serial.decode(ids[i]));
        auto context = plan.create_context();
        const int count = static_cast<int>(cases.size());
        // Balance slot and predecessor effects with a rotated zigzag.
        for (int trial = -1; trial < count; ++trial) {
            for (int slot = 0; slot < count; ++slot) {
                const int offset = slot % 2 ? (slot + 1) / 2 : -slot / 2;
                const auto& c = cases[(count + trial + offset) % count];
                context.reset();
                context.set_thread_pool(c.pool);
                auto empty = [&] { c.pool->parallel_for(c.pool->size(), [](auto, auto) {}); };
                const double bind = time_ms([&] {
                                        for (int i = 0; i < 16; ++i) {
                                            ThreadPool::CallerBinding binding(c.pool.get());
                                        }
                                    }) *
                                    1000 / 16;
                double idle, dispatch;
                {
                    ThreadPool::CallerBinding binding(c.pool.get());
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    idle = time_ms(empty) * 1000;
                    dispatch = time_ms([&] {
                                   for (int i = 0; i < 64; ++i)
                                       empty();
                               }) *
                               1000 / 64;
                }
                Tensor y;
                const double prefill = time_ms([&] { y = context.prefill(prompt); });
                check(y, expected[0]);
                double decode = 0;
                for (int i = 0; i < 4; ++i) {
                    decode += time_ms([&] { y = context.decode(ids[i]); });
                    check(y, expected[i + 1]);
                }
                if (trial >= 0)
                    std::cout << length << ',' << trial << ',' << slot << ',' << c.name << ','
                              << dispatch << ',' << idle << ',' << prefill << ',' << decode / 4
                              << ',' << bind << std::endl;
            }
        }
    }
}

void compare_adaptive(const cpu::DecoderPlan& plan, const std::vector<std::int32_t>& ids) {
    using cpu::ThreadPool;
    const std::shared_ptr<ThreadPool> pools[] = {
        std::make_shared<ThreadPool>(4),
        std::make_shared<ThreadPool>(16),
        std::make_shared<ThreadPool>(16, cpu::ThreadPolicy::Adaptive)};
    const char* names[] = {"fixed4", "fixed16", "adaptive16"};
    const int order[][3] = {{0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {2, 0, 1}, {1, 0, 2}};
    Projection query(1, 576, true), ffn(1, 1536);
    std::cout << "prompt,trial,slot,policy,query_us,ffn_us,prefill_ms,decode_ms\n";
    for (int length : {4, 32}) {
        const std::vector<std::int32_t> prompt(ids.begin(), ids.begin() + length);
        auto serial = plan.create_context();
        std::vector<Tensor> expected;
        expected.push_back(serial.prefill(prompt));
        for (int i = 0; i < 4; ++i)
            expected.push_back(serial.decode(ids[i]));
        auto context = plan.create_context();
        for (int trial = -1; trial < 6; ++trial) {
            int slot = 0;
            for (int id : order[(trial + 6) % 6]) {
                context.reset();
                context.set_thread_pool(pools[id]);
                const auto q = query.measure(pools[id].get(), 24);
                const auto up = ffn.measure(pools[id].get(), 16);
                Tensor y;
                const auto prefill = time_ms([&] { y = context.prefill(prompt); });
                check(y, expected[0]);
                double decode = 0;
                for (int i = 0; i < 4; ++i) {
                    decode += time_ms([&] { y = context.decode(ids[i]); });
                    check(y, expected[i + 1]);
                }
                if (trial >= 0)
                    std::cout << length << ',' << trial << ',' << slot << ',' << names[id] << ','
                              << q * 1000 << ',' << up * 1000 << ',' << prefill << ',' << decode / 4
                              << '\n';
                ++slot;
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    const bool adaptive = argc == 3 && std::string_view(argv[2]) == "--compare-adaptive";
    const bool hybrid = argc == 3 && std::string_view(argv[2]) == "--compare-hybrid";
    if (argc != 2 && !adaptive && !hybrid &&
        !(argc == 3 && std::string_view(argv[2]) == "--reverse"))
        throw std::invalid_argument("usage: tinyinfer_thread_bench model.mpf "
                                    "[--reverse|--compare-adaptive|--compare-hybrid]");
    const auto model = cpu::load_mpfx_decoder(argv[1], hybrid ? 68 : 36);
    std::vector<std::int32_t> ids;
    for (int i = 0; i < (hybrid ? 64 : 32); ++i)
        ids.push_back((1 + 123 * i + 17 * i * i) % model.config.vocabulary);
    if (hybrid) {
        compare_hybrid(model.plan, ids);
        return 0;
    }
    if (adaptive) {
        compare_adaptive(model.plan, ids);
        return 0;
    }
    auto serial = model.plan.create_context();
    std::vector<Tensor> expected;
    expected.push_back(serial.prefill(ids));
    for (int i = 0; i < 4; ++i)
        expected.push_back(serial.decode(ids[i]));
    Projection head(1, 49152), up(32, 1536);
    std::vector<unsigned> counts{1, 2, 4, 6, 8, 12, 16, 24, 32};
    if (argc == 3)
        std::reverse(counts.begin(), counts.end());
    std::cout
        << "threads,trial,head_ms,head_effective_GB_s,up_ms,up_GFLOP_s,prefill_ms,decode_ms\n";
    for (auto threads : counts) {
        if (std::thread::hardware_concurrency() && threads > std::thread::hardware_concurrency())
            continue;
        auto pool = std::make_shared<cpu::ThreadPool>(threads);
        auto context = model.plan.create_context();
        context.set_thread_pool(pool);
        for (int trial = -1; trial < 3; ++trial) {
            const auto gemv = head.measure(pool.get(), 3);
            const auto gemm = up.measure(pool.get(), 8);
            context.reset();
            Tensor y;
            const auto prefill = time_ms([&] { y = context.prefill(ids); });
            check(y, expected[0]);
            double decode = 0;
            for (int i = 0; i < 4; ++i) {
                decode += time_ms([&] { y = context.decode(ids[i]); });
                check(y, expected[i + 1]);
            }
            if (trial >= 0)
                std::cout << threads << ',' << trial << ',' << gemv << ','
                          << head.weights.size_bytes() / (gemv * 1e6) << ',' << gemm << ','
                          << 2.0 * 32 * 576 * 1536 / (gemm * 1e6) << ',' << prefill << ','
                          << decode / 4 << std::endl;
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
