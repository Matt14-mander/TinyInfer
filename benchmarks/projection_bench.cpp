#include "tinyinfer/backend/cpu/matmul_kernel.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace tinyinfer;
using Clock = std::chrono::steady_clock;

// Hot, repeated projections isolate row blocking and compact column tails
// from model loading, memory streaming and thread-pool wakeups.
void int8_tiles() {
    constexpr int k = 576;
    std::cout << "m,k,n,trial,us\n";
    for (int n : {63, 1536}) {
        Tensor w({k, n});
        for (std::size_t i = 0; i < w.numel(); ++i)
            w.data<float>()[i] = (int((i * 17 + i / n) % 31) - 15) / 16.f;
        cpu::PackedMatMulRhs packed(w, false, cpu::WeightLayout::Int8Panel64);
        for (int m : {1, 3, 8, 32}) {
            Tensor x({m, k}), y({m, n});
            for (std::size_t i = 0; i < x.numel(); ++i)
                x.data<float>()[i] = (int(i % 13) - 6) / 8.f;
            const int repeats = std::max(1, 16000000 / (m * k * n));
            for (int trial = -1; trial < 11; ++trial) {
                const auto start = Clock::now();
                for (int i = 0; i < repeats; ++i) {
                    if (m == 1)
                        cpu::gemv_packed_simd(x, packed, y);
                    else
                        cpu::prefill_packed_simd(x, packed, y);
                }
                const auto us =
                    std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                if (trial >= 0)
                    std::cout << m << ',' << k << ',' << n << ',' << trial << ',' << us / repeats
                              << '\n';
            }
        }
    }
}

void compare_short(const char* name,
                   int k,
                   int n,
                   const std::vector<cpu::PackedMatMulRhs>& packed) {
    for (int m : {2, 3, 4}) {
        Tensor x({m, k}), baseline({m, n}), wide({m, n}), candidate({m, n});
        for (std::size_t i = 0; i < x.numel(); ++i)
            x.data<float>()[i] = (int(i % 13) - 6) / 8.f;
        Tensor* outputs[] = {&baseline, &wide, &candidate};
        // Each variant occupies every timing slot twice per six sweeps.
        constexpr int order[][3] = {
            {0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {2, 0, 1}, {1, 0, 2}};
        for (int trial = -1; trial < 12; ++trial) {
            double us[3]{};
            for (int id : order[(trial + 6) % 6]) {
                const auto start = Clock::now();
                for (const auto& weight : packed) {
                    if (id == 1)
                        cpu::matmul_packed_simd(x, weight, wide, {32, 256, 32});
                    else
                        cpu::prefill_packed_simd(x, weight, *outputs[id], id == 2);
                }
                us[id] = std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
                         packed.size();
            }
            for (std::size_t i = 0; i < baseline.numel(); ++i)
                if (candidate.at(i) != baseline.at(i) || wide.at(i) != baseline.at(i))
                    throw std::runtime_error("short projection mismatch");
            if (trial >= 0)
                std::cout << name << ',' << m << ',' << k << ',' << n << ',' << packed.size() << ','
                          << trial << ',' << us[0] << ',' << us[1] << ',' << us[2] << '\n';
        }
    }
}

void run(const char* name, int k, int n, bool last_row_only, bool short_only) {
    // Rotate at least 64 MiB of packed weights to approximate cross-layer reuse distance.
    // A single LM head already exceeds that budget.
    const std::size_t bytes = sizeof(float) * std::size_t(k) * n;
    const auto copies = (64 * 1024 * 1024 + bytes - 1) / bytes;
    Tensor w({k, n});
    auto* values = w.data<float>();
    for (std::size_t i = 0; i < w.numel(); ++i)
        values[i] = (int((i * 17 + i / n) % 31) - 15) / 16.f;
    std::vector<cpu::PackedMatMulRhs> packed;
    packed.reserve(copies);
    for (std::size_t i = 0; i < copies; ++i)
        packed.emplace_back(w);
    if (short_only)
        return compare_short(name, k, n, packed);

    for (int m : {1, 4, 15, 32}) {
        if (last_row_only && m != 1)
            continue;
        Tensor x({m, k}), y({m, n});
        for (std::size_t i = 0; i < x.numel(); ++i)
            x.data<float>()[i] = (int(i % 13) - 6) / 8.f;
        for (auto count : {std::size_t{1}, copies}) {
            for (int tile : {32, 256, 0}) {
                // Tile 0 selects the specialized kernel for this row count.
                const cpu::MatMulBlockSize block{32, static_cast<std::size_t>(tile), 32};
                auto sweep = [&] {
                    const auto start = Clock::now();
                    for (std::size_t j = 0; j < count; ++j) {
                        if (tile)
                            cpu::matmul_packed_simd(x, packed[j], y, block);
                        else if (m == 1)
                            cpu::gemv_packed_simd(x, packed[j], y);
                        else
                            cpu::prefill_packed_simd(x, packed[j], y);
                    }
                    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
                           count;
                };
                sweep();
                std::vector<double> us;
                for (int r = 0; r < 7; ++r)
                    us.push_back(sweep());
                std::sort(us.begin(), us.end());
                // Dyadic operands make the dot products exact in FP32 for these shapes.
                for (int row = 0; row < m; ++row)
                    for (int col : {0, 7, n / 2, n - 1}) {
                        double ref = 0;
                        for (int j = 0; j < k; ++j)
                            ref += double(x.data<float>()[row * k + j]) * values[j * n + col];
                        if (y.data<float>()[row * n + col] != ref)
                            throw std::runtime_error("dot mismatch");
                    }
                const double t = us[3];
                std::cout << name << ',' << m << ',' << k << ',' << n << ',' << count << ',' << tile
                          << ',' << cpu::matmul_simd_width() << ',' << t << ','
                          << 2.0 * m * k * n / (1000 * t) << ',' << bytes / (1000 * t) << '\n';
            }
            if (copies == 1)
                break; // Same working set for both cases.
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--int8-tiles") {
        int8_tiles();
        return 0;
    }
    const bool short_only = argc == 2 && std::string_view(argv[1]) == "--compare-short";
    if (argc != 1 && !short_only) {
        std::cerr << "usage: tinyinfer_projection_bench [--compare-short|--int8-tiles]\n";
        return 1;
    }
    if (short_only)
        std::cout << "projection,m,k,n,weight_copies,trial,p93_us,wide_us,new_us\n";
    else
        std::cout
            << "projection,m,k,n,weight_copies,column_tile,simd_lanes,us,gflops,weight_gb_s\n";
    run("q_o", 576, 576, false, short_only);
    run("k_v", 576, 192, false, short_only);
    run("up_gate", 576, 1536, false, short_only);
    run("down", 1536, 576, false, short_only);
    if (!short_only)
        run("lm_head", 576, 49152, true, false);
}
