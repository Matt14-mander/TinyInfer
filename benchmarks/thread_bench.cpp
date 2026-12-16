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

template<class Fn>
double time_ms(Fn fn) {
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
    Projection(int m, int n) : input(values(m, 576)), output({m, n}),
        reference({m, n}), weights(values(576, n)) {
        run(reference, nullptr);
    }
    void run(Tensor& y, cpu::ThreadPool* pool) {
        if (input.shape()[0] == 1) cpu::gemv_packed_simd(input, weights, y, pool);
        else cpu::prefill_packed_simd(input, weights, y, true, pool);
    }
    double measure(cpu::ThreadPool* pool, int repeats) {
        const auto ms = time_ms([&] {
            for (int i = 0; i < repeats; ++i) run(output, pool);
        });
        check(output, reference);
        return ms / repeats;
    }
};
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && !(argc == 3 && std::string_view(argv[2]) == "--reverse"))
        throw std::invalid_argument("usage: tinyinfer_thread_bench model.mpf [--reverse]");
    const auto model = cpu::load_mpfx_decoder(argv[1], 36);
    std::vector<std::int32_t> ids;
    for (int i = 0; i < 32; ++i) ids.push_back((1 + 123*i + 17*i*i) % model.config.vocabulary);
    auto serial = model.plan.create_context();
    std::vector<Tensor> expected;
    expected.push_back(serial.prefill(ids));
    for (int i = 0; i < 4; ++i) expected.push_back(serial.decode(ids[i]));
    Projection head(1, 49152), up(32, 1536);
    std::vector<unsigned> counts{1, 2, 4, 6, 8, 12, 16, 24, 32};
    if (argc == 3) std::reverse(counts.begin(), counts.end());
    std::cout << "threads,trial,head_ms,head_effective_GB_s,up_ms,up_GFLOP_s,prefill_ms,decode_ms\n";
    for (auto threads : counts) {
        if (std::thread::hardware_concurrency() && threads > std::thread::hardware_concurrency()) continue;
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
                check(y, expected[i+1]);
            }
            if (trial >= 0)
                std::cout << threads << ',' << trial << ',' << gemv << ',' << head.weights.size_bytes() / (gemv * 1e6)
                          << ',' << gemm << ',' << 2.0 * 32 * 576 * 1536 / (gemm * 1e6)
                          << ',' << prefill << ',' << decode / 4 << std::endl;
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
