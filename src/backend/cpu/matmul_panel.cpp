#include "matmul_internal.h"
#include <algorithm>
#include <type_traits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tinyinfer::cpu {

using matmul_detail::project_int8;
using matmul_detail::split_columns;
using matmul_detail::validate_packed_matmul;

#if defined(__AVX2__)
namespace {
inline __m256 load_weights(const float* w) {
    return _mm256_loadu_ps(w);
}
template <class Weight> inline __m256 packed_mac(__m256 x, __m256 w, __m256 sum) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(x, w, sum);
#else
#if defined(TINYINFER_MSVC_INT8_FMA)
    if constexpr (std::is_same_v<Weight, std::int8_t>)
        return _mm256_fmadd_ps(x, w, sum);
#endif
    return _mm256_add_ps(sum, _mm256_mul_ps(x, w));
#endif
}

inline __m256 load_weights(const std::int8_t* w) {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
}

// Only rescale once per K group, keeping partial sums in output storage.
inline void store_group(float* out, __m256 sum, const float* scales, bool first) {
    if (scales) {
        sum = _mm256_mul_ps(sum, _mm256_loadu_ps(scales));
        if (!first)
            sum = _mm256_add_ps(_mm256_loadu_ps(out), sum);
    }
    _mm256_storeu_ps(out, sum);
}

// One pair of weight vectors feeds up to six rows. Keep each dot product
// independent so register blocking never changes the reduction order.
template <int Rows, class Weight>
void prefill_tile(const float* x,
                  std::size_t stride,
                  const Weight* w,
                  std::size_t pitch,
                  float* y,
                  std::size_t n,
                  std::size_t depth,
                  bool first,
                  const float* scales = nullptr) {
    auto load = [first, scales](const float* p) {
        return first || scales ? _mm256_setzero_ps() : _mm256_loadu_ps(p);
    };
    auto a0 = load(y), a1 = load(y + 8);
    __m256 b0, b1, c0, c1, d0, d1, e0, e1, f0, f1;
    if constexpr (Rows >= 2) {
        b0 = load(y + n);
        b1 = load(y + n + 8);
    }
    if constexpr (Rows >= 3) {
        c0 = load(y + 2 * n);
        c1 = load(y + 2 * n + 8);
    }
    if constexpr (Rows >= 4) {
        d0 = load(y + 3 * n);
        d1 = load(y + 3 * n + 8);
    }
    if constexpr (Rows >= 5) {
        e0 = load(y + 4 * n);
        e1 = load(y + 4 * n + 8);
    }
    if constexpr (Rows >= 6) {
        f0 = load(y + 5 * n);
        f1 = load(y + 5 * n + 8);
    }
    for (std::size_t k = 0; k < depth; ++k) {
        const auto lo = load_weights(w + k * pitch);
        const auto hi = load_weights(w + k * pitch + 8);
        auto update = [&](float scalar, __m256& left, __m256& right) {
            const auto v = _mm256_set1_ps(scalar);
            left = packed_mac<Weight>(v, lo, left);
            right = packed_mac<Weight>(v, hi, right);
        };
        update(x[k], a0, a1);
        if constexpr (Rows >= 2)
            update(x[stride + k], b0, b1);
        if constexpr (Rows >= 3)
            update(x[2 * stride + k], c0, c1);
        if constexpr (Rows >= 4)
            update(x[3 * stride + k], d0, d1);
        if constexpr (Rows >= 5)
            update(x[4 * stride + k], e0, e1);
        if constexpr (Rows >= 6)
            update(x[5 * stride + k], f0, f1);
    }
    auto store = [scales, first](float* p, __m256 lo, __m256 hi) {
        store_group(p, lo, scales, first);
        store_group(p + 8, hi, scales ? scales + 8 : nullptr, first);
    };
    store(y, a0, a1);
    if constexpr (Rows >= 2)
        store(y + n, b0, b1);
    if constexpr (Rows >= 3)
        store(y + 2 * n, c0, c1);
    if constexpr (Rows >= 4)
        store(y + 3 * n, d0, d1);
    if constexpr (Rows >= 5)
        store(y + 4 * n, e0, e1);
    if constexpr (Rows >= 6)
        store(y + 5 * n, f0, f1);
}
} // namespace
#endif

void prefill_packed_simd(const Tensor& lhs,
                         const PackedMatMulRhs& rhs,
                         Tensor& output,
                         bool optimize_short,
                         ThreadPool* pool) {
    if (rhs.layout() == WeightLayout::Int8Panel64) {
        validate_packed_matmul(lhs, rhs, output);
        return project_int8(lhs, rhs, output, pool);
    }
#if defined(__AVX2__)
    validate_packed_matmul(lhs, rhs, output);
    const auto m = static_cast<std::size_t>(lhs.shape()[0]);
    const auto n = rhs.columns(), inner = rhs.inner();
    if (m >= 2 && n && n % 16 == 0 && inner && lhs.strides()[1] == 1) {
        const auto stride = static_cast<std::size_t>(lhs.strides()[0]);
        const auto* x = lhs.data<float>();
        auto* y = output.data<float>();
        // With a single row tile, stream adjacent columns of fewer weight
        // rows while the partial output fits in 24 KiB. Larger chunks reuse
        // the original 64 x 64 panel across multiple row tiles.
        const bool short_chunk = optimize_short && m <= 4 && n >= 512 && n <= 1536;
        const std::size_t nc = short_chunk ? n : 64;
        const std::size_t kc = short_chunk ? 16 : 64;
        // Give each worker adjacent vectors on wide panels so it consumes
        // both halves of adjacent cache lines before handing off work.
        const std::size_t tile = rhs.layout() == WeightLayout::Panel64 && n >= 1024 ? 32 : 16;
        split_columns(pool, m, rhs, tile, [&](std::size_t first, std::size_t last) {
            for (std::size_t j = first; j < last; j += nc) {
                for (std::size_t k = 0; k < inner; k += kc) {
                    const auto depth = std::min(kc, inner - k);
                    for (auto col = j; col < std::min(j + nc, last); col += 16) {
                        const auto pitch = rhs.row_stride();
                        const auto* w = rhs.column_data(col) + k * pitch;
                        std::size_t row = 0;
                        for (; row + 4 <= m; row += 4)
                            prefill_tile<4>(x + row * stride + k,
                                            stride,
                                            w,
                                            pitch,
                                            y + row * n + col,
                                            n,
                                            depth,
                                            k == 0);
                        if (row == m)
                            continue;
                        const auto* tail = x + row * stride + k;
                        auto* dst = y + row * n + col;
                        switch (m - row) {
                        case 1:
                            prefill_tile<1>(tail, stride, w, pitch, dst, n, depth, k == 0);
                            break;
                        case 2:
                            prefill_tile<2>(tail, stride, w, pitch, dst, n, depth, k == 0);
                            break;
                        case 3:
                            prefill_tile<3>(tail, stride, w, pitch, dst, n, depth, k == 0);
                            break;
                        }
                    }
                }
            }
        });
        return;
    }
#else
    (void)optimize_short;
#endif
    matmul_packed_simd(lhs, rhs, output, {}, pool);
}

#if defined(__AVX2__)
namespace {
// Consume one contiguous panel per worker. Eight independent accumulators
// keep the output in registers until the entire K dimension is complete.
template <class Weight>
void gemv_panel64(const float* x,
                  std::size_t stride,
                  const Weight* w,
                  std::size_t inner,
                  float* y,
                  const float* scales = nullptr,
                  bool first = true) {
    auto a = _mm256_setzero_ps();
    auto b = a, c = a, d = a, e = a, f = a, g = a, h = a;
    for (std::size_t k = 0; k < inner; ++k, w += 64) {
        const auto v = _mm256_set1_ps(x[k * stride]);
        auto update = [v](__m256 sum, const Weight* weights) {
            const auto values = load_weights(weights);
            return packed_mac<Weight>(v, values, sum);
        };
        a = update(a, w);
        b = update(b, w + 8);
        c = update(c, w + 16);
        d = update(d, w + 24);
        e = update(e, w + 32);
        f = update(f, w + 40);
        g = update(g, w + 48);
        h = update(h, w + 56);
    }
    auto store = [&](int offset, __m256 sum) {
        store_group(y + offset, sum, scales ? scales + offset : nullptr, first);
    };
    store(0, a);
    store(8, b);
    store(16, c);
    store(24, d);
    store(32, e);
    store(40, f);
    store(48, g);
    store(56, h);
}
} // namespace
#endif

namespace matmul_detail {
void project_int8(const Tensor& lhs, const PackedMatMulRhs& rhs, Tensor& output, ThreadPool* pool) {
    const auto group = rhs.group_size();
    const auto m = static_cast<std::size_t>(lhs.shape()[0]);
    const auto n = rhs.columns(), inner = rhs.inner();
    if (!m || !n)
        return;
    auto* y = output.data<float>();
    if (!inner) {
        std::fill_n(y, output.numel(), 0.f);
        return;
    }
    const auto* x = lhs.data<float>();
    const auto stride = static_cast<std::size_t>(lhs.strides()[0]);
    const auto step = static_cast<std::size_t>(lhs.strides()[1]);
    const std::size_t tile = m == 1 ? 64 : 16;
    split_columns(pool, m, rhs, tile, [&](std::size_t first, std::size_t last) {
        for (auto j = first; j < last; j += tile) {
            const auto panel = j / 64 * 64;
            const auto pitch = std::min<std::size_t>(64, n - panel);
            const auto width = std::min(tile, last - j);
            for (std::size_t k = 0, g = 0; k < inner; k += group, ++g) {
                const auto depth = std::min(group, inner - k);
                const auto* w = rhs.int8_data() + panel * inner + k * pitch + (j - panel);
                const auto* scale = rhs.scales() + g * n + j;
                const auto* input = x + k * step;
                std::size_t scalar_begin = 0;
#if defined(__AVX2__)
                if (m == 1 && width == 64) {
                    gemv_panel64(input, step, w, depth, y + j, scale, k == 0);
                    continue;
                }
                if (width == 16 && step == 1) {
                    // Twelve accumulators + two converted vectors + one broadcast
                    // fit in the sixteen AVX2 registers on x86-64.
#if defined(__FMA__) || defined(TINYINFER_MSVC_INT8_FMA)
                    constexpr int rows = 6;
#else
                    constexpr int rows = 4;
#endif
                    std::size_t r = 0;
                    for (; r + rows <= m; r += rows)
                        prefill_tile<rows>(input + r * stride,
                                           stride,
                                           w,
                                           pitch,
                                           y + r * n + j,
                                           n,
                                           depth,
                                           k == 0,
                                           scale);
                    if (r == m)
                        continue;
                    const auto* tail = input + r * stride;
                    auto* dst = y + r * n + j;
                    switch (m - r) {
                    case 1:
                        prefill_tile<1>(tail, stride, w, pitch, dst, n, depth, k == 0, scale);
                        break;
                    case 2:
                        prefill_tile<2>(tail, stride, w, pitch, dst, n, depth, k == 0, scale);
                        break;
                    case 3:
                        prefill_tile<3>(tail, stride, w, pitch, dst, n, depth, k == 0, scale);
                        break;
                    case 4:
                        prefill_tile<4>(tail, stride, w, pitch, dst, n, depth, k == 0, scale);
                        break;
                    case 5:
                        prefill_tile<5>(tail, stride, w, pitch, dst, n, depth, k == 0, scale);
                        break;
                    }
                    continue;
                }
                // Compact panels can end anywhere within a cache line.
                // Never widen a load across the final eight signed bytes.
                for (; scalar_begin + 8 <= width; scalar_begin += 8) {
                    for (std::size_t r = 0; r < m; ++r) {
                        auto sum = _mm256_setzero_ps();
                        for (std::size_t t = 0; t < depth; ++t) {
                            const auto v = _mm256_set1_ps(input[r * stride + t * step]);
                            sum = packed_mac<std::int8_t>(
                                v, load_weights(w + t * pitch + scalar_begin), sum);
                        }
                        store_group(
                            y + r * n + j + scalar_begin, sum, scale + scalar_begin, k == 0);
                    }
                }
#endif
                // Last 0..7 columns, or the complete tile on portable builds.
                for (std::size_t r = 0; r < m; ++r) {
                    for (std::size_t c = scalar_begin; c < width; ++c) {
                        float sum = 0;
                        for (std::size_t t = 0; t < depth; ++t)
                            sum += input[r * stride + t * step] * w[t * pitch + c];
                        auto& out = y[r * n + j + c];
                        out = (k ? out : 0.f) + sum * scale[c];
                    }
                }
            }
        }
    });
}
} // namespace matmul_detail

void gemv_packed_simd(const Tensor& lhs,
                      const PackedMatMulRhs& rhs,
                      Tensor& output,
                      ThreadPool* pool) {
    validate_packed_matmul(lhs, rhs, output);
    if (lhs.shape()[0] != 1)
        throw std::invalid_argument("GEMV requires one input row");
    if (rhs.layout() == WeightLayout::Int8Panel64)
        return project_int8(lhs, rhs, output, pool);
#if defined(__AVX2__)
    const auto n = rhs.columns();
    if (n >= 8 && rhs.inner() > 0) {
        const auto* x = lhs.data<float>();
        const auto stride = static_cast<std::size_t>(lhs.strides()[1]);
        auto* y = output.data<float>();
        if (rhs.layout() == WeightLayout::Panel64) {
            split_columns(pool, 1, rhs, 64, [&](std::size_t first, std::size_t last) {
                for (auto j = first; j < last; j += 64)
                    gemv_panel64(x, stride, rhs.column_data(j), rhs.inner(), y + j);
            });
            return;
        }
        // Stream adjacent weights while keeping up to 16 KiB of partial sums hot.
        // Each output follows the packed GEMM's K order and FMA policy.
        constexpr std::size_t tile = 4096;
        split_columns(pool, 1, rhs, 16, [&](std::size_t first, std::size_t last) {
            for (std::size_t begin = first; begin < last; begin += tile) {
                const auto end = std::min(last, begin + tile);
                std::fill(y + begin, y + end, 0.f);
                for (std::size_t k = 0; k < rhs.inner(); ++k) {
                    const auto* w = rhs.data() + k * n;
                    const float scalar = x[k * stride];
                    const auto a = _mm256_set1_ps(scalar);
                    auto j = begin;
                    for (; j + 8 <= end; j += 8) {
                        const auto b = _mm256_loadu_ps(w + j);
                        const auto sum = _mm256_loadu_ps(y + j);
#if defined(__FMA__)
                        _mm256_storeu_ps(y + j, _mm256_fmadd_ps(a, b, sum));
#else
                        _mm256_storeu_ps(y + j, _mm256_add_ps(sum, _mm256_mul_ps(a, b)));
#endif
                    }
                    for (; j < end; ++j)
                        y[j] += scalar * w[j];
                }
            }
        });
        return;
    }
#endif
    matmul_packed_simd(lhs, rhs, output, {}, pool);
}

} // namespace tinyinfer::cpu
