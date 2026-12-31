// Standalone AVX-VNNI paired test for the preinterleaved G64 panel kernel.
// Build with the same AVX2 options as matmul_kernel.cpp.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../src/backend/cpu/w8a8_simd.h"

using namespace tinyinfer::cpu::w8a8;
namespace {
constexpr int width = 576, columns = 1536, depth = 64, groups = width / depth;

template <bool Updated>
void project(int rows,
             const std::int8_t* x,
             const std::int8_t* w,
             float* y,
             const float* sx,
             const float* sw) {
    for (int j = 0; j < columns; j += 32) {
        const auto* panel = w + j * depth;
        if constexpr (Updated) {
            panel32<true, true>(
                x, panel, y + j, sx, sw + j, rows, width, columns, 64, groups, depth, true);
        } else {
            rows32<true, true>(x,
                               y + j,
                               sx,
                               sw + j,
                               rows,
                               width,
                               columns,
                               groups,
                               depth,
                               true,
                               [panel](std::size_t k) { return load_block(panel + k * 32); });
        }
    }
}
} // namespace

int main() {
    if (!has_vnni()) {
        std::cerr << "AVX-VNNI required\n";
        return 1;
    }
    std::vector<std::int8_t> x(16 * width), w(depth * columns);
    std::vector<float> y(16 * columns), out = y, sx(16 * groups, 1.f), sw(columns, 1.f);
    for (int i = 0; i < 16 * width; ++i)
        x[i] = i % 255 - 127;
    for (int i = 0; i < depth * columns; ++i)
        w[i] = i % 253 - 126;
    std::cout << "batch,trial,old_us,new_us\n";
    using Clock = std::chrono::steady_clock;
    constexpr int repeats = 500;
    for (int b : {4, 5, 8, 16}) {
        for (int trial = -2; trial < 11; ++trial) {
            double t[2];
            for (int pass = 0; pass < 2; ++pass) {
                const int id = (trial + 2 + pass) % 2;
                auto fn = id ? project<true> : project<false>;
                const auto start = Clock::now();
                for (int i = 0; i < repeats; ++i)
                    fn(b, x.data(), w.data(), id ? out.data() : y.data(), sx.data(), sw.data());
                t[id] = std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
                        repeats;
            }
            if (y != out) {
                std::cerr << "panel mismatch\n";
                return 2;
            }
            if (trial >= 0)
                std::cout << b << ',' << trial << ',' << t[0] << ',' << t[1] << '\n';
        }
    }
}
