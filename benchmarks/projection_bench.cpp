#include "tinyinfer/backend/cpu/matmul_kernel.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace tinyinfer;
using Clock = std::chrono::steady_clock;

void run(const char* name, int k, int n, bool last_row_only) {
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
    for (std::size_t i = 0; i < copies; ++i) packed.emplace_back(w);

    for (int m : {1, 4, 15, 32}) {
        if (last_row_only && m != 1) continue;
        Tensor x({m, k}), y({m, n});
        for (std::size_t i = 0; i < x.numel(); ++i) x.data<float>()[i] = (int(i % 13) - 6) / 8.f;
        for (auto count : {std::size_t{1}, copies}) {
            for (int tile : {32, 256, 0}) {
                // Tile 0 selects the specialized kernel for this row count.
                const cpu::MatMulBlockSize block{32, static_cast<std::size_t>(tile), 32};
                auto sweep = [&] {
                    const auto start = Clock::now();
                    for (std::size_t j = 0; j < count; ++j) {
                        if (tile) cpu::matmul_packed_simd(x, packed[j], y, block);
                        else if (m == 1) cpu::gemv_packed_simd(x, packed[j], y);
                        else cpu::prefill_packed_simd(x, packed[j], y);
                    }
                    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / count;
                };
                sweep();
                std::vector<double> us;
                for (int r = 0; r < 7; ++r) us.push_back(sweep());
                std::sort(us.begin(), us.end());
                // Dyadic operands make the dot products exact in FP32 for these shapes.
                for (int row = 0; row < m; ++row)
                    for (int col : {0, 7, n/2, n-1}) {
                        double ref = 0;
                        for (int j = 0; j < k; ++j)
                            ref += double(x.data<float>()[row*k+j]) * values[j*n+col];
                        if (y.data<float>()[row*n+col] != ref) throw std::runtime_error("dot mismatch");
                    }
                const double t = us[3];
                std::cout << name << ',' << m << ',' << k << ',' << n << ',' << count << ','
                          << tile << ',' << cpu::matmul_simd_width() << ',' << t << ','
                          << 2.0*m*k*n/(1000*t) << ',' << bytes/(1000*t) << '\n';
            }
            if (copies == 1) break;  // Same working set for both cases.
        }
    }
}
}  // namespace

int main() {
    std::cout << "projection,m,k,n,weight_copies,column_tile,simd_lanes,us,gflops,weight_gb_s\n";
    run("q_o", 576, 576, false);
    run("k_v", 576, 192, false);
    run("up_gate", 576, 1536, false);
    run("down", 1536, 576, false);
    run("lm_head", 576, 49152, true);
}
