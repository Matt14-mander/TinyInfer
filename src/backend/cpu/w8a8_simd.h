#pragma once

// This header is private to the AVX2 projection translation unit.
#include <cstring>
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace tinyinfer::cpu::w8a8 {

#if defined(__AVXVNNI__) || (defined(_MSC_VER) && _MSC_VER >= 1934 && !defined(__clang__))
#define TINYINFER_HAS_AVX_VNNI 1
#endif

inline bool has_vnni() noexcept {
#if defined(TINYINFER_HAS_AVX_VNNI)
    // AVX2 builds already require OS support for YMM registers. Check
    // AVX-VNNI (7.1:EAX[4]), not AVX512_VNNI (7.0:ECX[11]).
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, 7, 0);
    if (regs[0] < 1)
        return false;
    __cpuidex(regs, 7, 1);
    return (regs[0] & 16) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && a >= 1 &&
           __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & 16);
#endif
#else
    return false;
#endif
}

// Match std::round at half-integers and just below them. Adding 0.5
// before truncating would incorrectly round nextafter(0.5f, 0.f) up.
inline void quantize8(const float* x, float scale, std::int8_t* out) {
    const auto v = _mm256_div_ps(_mm256_loadu_ps(x), _mm256_set1_ps(scale));
    const auto magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.f), v);
    const auto whole = _mm256_floor_ps(magnitude);
    const auto up =
        _mm256_cmp_ps(_mm256_sub_ps(magnitude, whole), _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    const auto rounded = _mm256_sub_epi32(_mm256_cvttps_epi32(whole), _mm256_castps_si256(up));
    const auto signed_value = _mm256_sign_epi32(_mm256_min_epi32(rounded, _mm256_set1_epi32(127)),
                                                _mm256_castps_si256(v));
    const auto halves = _mm_packs_epi32(_mm256_castsi256_si128(signed_value),
                                        _mm256_extracti128_si256(signed_value, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out), _mm_packs_epi16(halves, halves));
}

// Transpose four adjacent K rows within each 128-bit lane. Each dword
// then holds four signed weights of one output column.
struct Block {
    __m256i a, b, c, d;
};

inline Block interleave(const std::int8_t* w, std::size_t pitch) {
    const auto load = [](const std::int8_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    const auto a = load(w), b = load(w + pitch);
    const auto c = load(w + 2 * pitch), d = load(w + 3 * pitch);
    const auto ab = _mm256_unpacklo_epi8(a, b), cd = _mm256_unpacklo_epi8(c, d);
    const auto ef = _mm256_unpackhi_epi8(a, b), gh = _mm256_unpackhi_epi8(c, d);
    return {_mm256_unpacklo_epi16(ab, cd),
            _mm256_unpackhi_epi16(ab, cd),
            _mm256_unpacklo_epi16(ef, gh),
            _mm256_unpackhi_epi16(ef, gh)};
}

template <bool Vnni> inline __m256i dot(__m256i sum, __m256i mag, __m256i x, __m256i w) {
    // |x| * sign(x)*w is exact because neither operand may contain -128.
    // PMADDUBSW cannot saturate: each pair is bounded by 2*127*127 = 32258.
    const auto signed_w = _mm256_sign_epi8(w, x);
#if defined(TINYINFER_HAS_AVX_VNNI)
    if constexpr (Vnni)
        return _mm256_dpbusd_avx_epi32(sum, mag, signed_w);
#endif
    const auto pair = _mm256_maddubs_epi16(mag, signed_w);
    return _mm256_add_epi32(sum, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)));
}

template <bool Vnni> inline void accumulate(Block& sums, const std::int8_t* x, const Block& w) {
    std::int32_t bits;
    std::memcpy(&bits, x, sizeof(bits));
    const auto v = _mm256_set1_epi32(bits);
    const auto mag = _mm256_abs_epi8(v);
    sums.a = dot<Vnni>(sums.a, mag, v, w.a);
    sums.b = dot<Vnni>(sums.b, mag, v, w.b);
    sums.c = dot<Vnni>(sums.c, mag, v, w.c);
    sums.d = dot<Vnni>(sums.d, mag, v, w.d);
}

template <bool Natural = false>
inline void store(float* dst, const Block& s, float sx, const float* sw, bool first) {
    const auto scale = _mm256_set1_ps(sx);
    auto write = [&](int i, __m256i sum) {
        const auto prev = first ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + i);
        const auto factor = _mm256_mul_ps(scale, _mm256_loadu_ps(sw + i));
        const auto value = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), factor);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(prev, value));
    };
    if constexpr (Natural) {
        write(0, s.a);
        write(8, s.b);
        write(16, s.c);
        write(24, s.d);
    } else {
        write(0, _mm256_permute2x128_si256(s.a, s.b, 0x20));
        write(8, _mm256_permute2x128_si256(s.c, s.d, 0x20));
        write(16, _mm256_permute2x128_si256(s.a, s.b, 0x31));
        write(24, _mm256_permute2x128_si256(s.c, s.d, 0x31));
    }
}

// Read four adjacent K bytes per column without imposing alignment or
// object-lifetime requirements on the original vector<int8_t> storage.
inline Block load_block(const std::int8_t* p) {
    static_assert(sizeof(Block) == 128);
    Block block;
    std::memcpy(&block, p, sizeof(block));
    return block;
}

// Decode both halves of a full panel together. The two independent dot
// products share the same four activation bytes and their magnitudes.
template <bool Vnni>
inline void gemv64(const std::int8_t* x,
                   const std::int8_t* w,
                   float* y,
                   float sx,
                   const float* sw,
                   std::size_t depth,
                   bool first) {
    Block lo{}, hi{};
    for (std::size_t k = 0; k < depth; k += 4) {
        accumulate<Vnni>(lo, x + k, load_block(w + k * 32));
        accumulate<Vnni>(hi, x + k, load_block(w + (depth + k) * 32));
    }
    store<true>(y, lo, sx, sw, first);
    store<true>(y + 32, hi, sx, sw + 32, first);
}

// Both nibbles use offset binary. Extract in registers just before the
// dot product so no expanded weight buffer is written or read.
template <bool Vnni>
inline void gemv64_int4(const std::int8_t* x,
                        const std::uint8_t* w,
                        float* y,
                        float sx,
                        const float* sw,
                        std::size_t depth,
                        bool first) {
    Block lo{}, hi{};
    const auto mask = _mm256_set1_epi8(15);
    const auto bias = _mm256_set1_epi8(8);
    for (std::size_t k = 0; k < depth; k += 4) {
        std::int32_t bits;
        std::memcpy(&bits, x + k, sizeof(bits));
        const auto v = _mm256_set1_epi32(bits);
        const auto mag = _mm256_abs_epi8(v);
        auto pair = [&](int offset, __m256i& l, __m256i& h) {
            const auto bytes =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k * 32 + offset));
            const auto low = _mm256_and_si256(bytes, mask);
            const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            l = dot<Vnni>(l, mag, v, _mm256_sub_epi8(low, bias));
            h = dot<Vnni>(h, mag, v, _mm256_sub_epi8(high, bias));
        };
        pair(0, lo.a, hi.a);
        pair(32, lo.b, hi.b);
        pair(64, lo.c, hi.c);
        pair(96, lo.d, hi.d);
    }
    store<true>(y, lo, sx, sw, first);
    store<true>(y + 32, hi, sx, sw + 32, first);
}

template <bool Vnni, bool Natural, class Load>
inline void rows32(const std::int8_t* x,
                   float* y,
                   const float* sx,
                   const float* sw,
                   std::size_t rows,
                   std::size_t width,
                   std::size_t n,
                   std::size_t groups,
                   std::size_t depth,
                   bool first,
                   Load load) {
    std::size_t r = 0;
    for (; r + 1 < rows; r += 2) {
        Block a{}, b{};
        const auto* input = x + r * width;
        for (std::size_t k = 0; k < depth; k += 4) {
            const auto& block = load(k);
            accumulate<Vnni>(a, input + k, block);
            accumulate<Vnni>(b, input + width + k, block);
        }
        store<Natural>(y + r * n, a, sx[r * groups], sw, first);
        store<Natural>(y + (r + 1) * n, b, sx[(r + 1) * groups], sw, first);
    }
    if (r < rows) {
        Block a{};
        for (std::size_t k = 0; k < depth; k += 4)
            accumulate<Vnni>(a, x + r * width + k, load(k));
        store<Natural>(y + r * n, a, sx[r * groups], sw, first);
    }
}

#if defined(TINYINFER_HAS_AVX_VNNI)
// 4 rows x 16 columns. Share each pair of weight vectors and one bias dot
// across four rows. XOR maps signed bytes to x+128. Subtract 128*sum(w)
// in integer space once per group, before applying the original FP32 scales.
inline void gemm4x32(const std::int8_t* x,
                     const std::int8_t* w,
                     float* y,
                     const float* sx,
                     const float* sw,
                     std::size_t width,
                     std::size_t n,
                     std::size_t groups,
                     std::size_t depth,
                     bool first) {
    const auto bias = _mm256_set1_epi8(-128);
    for (int col = 0; col < 32; col += 16) {
        __m256i a0{}, a1{}, b0{}, b1{}, c0{}, c1{}, d0{}, d1{}, z0{}, z1{};
        for (std::size_t k = 0; k < depth; k += 4) {
            auto* p = reinterpret_cast<const __m256i*>(w + k * 32 + col * 4);
            const auto lo = _mm256_loadu_si256(p);
            const auto hi = _mm256_loadu_si256(p + 1);
            z0 = _mm256_dpbusd_avx_epi32(z0, bias, lo);
            z1 = _mm256_dpbusd_avx_epi32(z1, bias, hi);
            auto update = [&](std::size_t row, __m256i& l, __m256i& h) {
                std::int32_t bits;
                std::memcpy(&bits, x + row * width + k, sizeof(bits));
                const auto v = _mm256_xor_si256(_mm256_set1_epi32(bits), bias);
                l = _mm256_dpbusd_avx_epi32(l, v, lo);
                h = _mm256_dpbusd_avx_epi32(h, v, hi);
            };
            update(0, a0, a1);
            update(1, b0, b1);
            update(2, c0, c1);
            update(3, d0, d1);
        }
        auto finish = [&](std::size_t row, __m256i l, __m256i h) {
            const auto scale = _mm256_set1_ps(sx[row * groups]);
            auto write = [&](int offset, __m256i sum) {
                auto* dst = y + row * n + col + offset;
                const auto prev = first ? _mm256_setzero_ps() : _mm256_loadu_ps(dst);
                const auto factor = _mm256_mul_ps(scale, _mm256_loadu_ps(sw + col + offset));
                _mm256_storeu_ps(
                    dst, _mm256_add_ps(prev, _mm256_mul_ps(_mm256_cvtepi32_ps(sum), factor)));
            };
            write(0, _mm256_sub_epi32(l, z0));
            write(8, _mm256_sub_epi32(h, z1));
        };
        finish(0, a0, a1);
        finish(1, b0, b1);
        finish(2, c0, c1);
        finish(3, d0, d1);
    }
}

// Keep the K4 weight layout and finish each group in the original FP32
// order. Compute -128*sum(w) once per 16 columns, then initialize the
// accumulators of every row tile with this signed correction. With G<=128
// the corrected dot and every intermediate fit comfortably in int32.
template <int R>
void reuse_bias(const std::int8_t* x,
                const std::int8_t* w,
                float* y,
                const float* sx,
                const float* sw,
                std::size_t rows,
                std::size_t width,
                std::size_t n,
                std::size_t groups,
                std::size_t depth,
                bool first) {
    static_assert(R >= 4 && R <= 6);
    const auto bias = _mm256_set1_epi8(-128);
    for (int col = 0; col < 32; col += 16) {
        __m256i z0{}, z1{};
        for (std::size_t k = 0; k < depth; k += 4) {
            const auto* p = reinterpret_cast<const __m256i*>(w + k * 32 + col * 4);
            z0 = _mm256_dpbusd_avx_epi32(z0, bias, _mm256_loadu_si256(p));
            z1 = _mm256_dpbusd_avx_epi32(z1, bias, _mm256_loadu_si256(p + 1));
        }
        z0 = _mm256_sub_epi32(_mm256_setzero_si256(), z0);
        z1 = _mm256_sub_epi32(_mm256_setzero_si256(), z1);
        for (std::size_t r = 0; r + R <= rows; r += R) {
            // Named pairs let the compiler keep accumulators in registers.
            __m256i a0 = z0, a1 = z1, b0 = z0, b1 = z1, c0 = z0, c1 = z1, d0 = z0, d1 = z1;
            [[maybe_unused]] __m256i e0 = z0, e1 = z1, f0 = z0, f1 = z1;
            const auto* input = x + r * width;
            for (std::size_t k = 0; k < depth; k += 4) {
                const auto* p = reinterpret_cast<const __m256i*>(w + k * 32 + col * 4);
                const auto lo = _mm256_loadu_si256(p);
                const auto hi = _mm256_loadu_si256(p + 1);
                auto update = [&](std::size_t row, __m256i& left, __m256i& right) {
                    std::int32_t bits;
                    std::memcpy(&bits, input + row * width + k, sizeof(bits));
                    const auto v = _mm256_xor_si256(_mm256_set1_epi32(bits), bias);
                    left = _mm256_dpbusd_avx_epi32(left, v, lo);
                    right = _mm256_dpbusd_avx_epi32(right, v, hi);
                };
                update(0, a0, a1);
                update(1, b0, b1);
                update(2, c0, c1);
                update(3, d0, d1);
                if constexpr (R >= 5)
                    update(4, e0, e1);
                if constexpr (R >= 6)
                    update(5, f0, f1);
            }
            auto finish = [&](std::size_t row, __m256i left, __m256i right) {
                auto* dst = y + (r + row) * n + col;
                const auto scale = _mm256_set1_ps(sx[(r + row) * groups]);
                auto write = [&](int off, __m256i dot) {
                    const auto prev = first ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + off);
                    const auto factor = _mm256_mul_ps(scale, _mm256_loadu_ps(sw + col + off));
                    _mm256_storeu_ps(
                        dst + off,
                        _mm256_add_ps(prev, _mm256_mul_ps(_mm256_cvtepi32_ps(dot), factor)));
                };
                write(0, left);
                write(8, right);
            };
            finish(0, a0, a1);
            finish(1, b0, b1);
            finish(2, c0, c1);
            finish(3, d0, d1);
            if constexpr (R >= 5)
                finish(4, e0, e1);
            if constexpr (R >= 6)
                finish(5, f0, f1);
        }
    }
    const auto done = rows - rows % R;
    if (done < rows)
        rows32<true, true>(x + done * width,
                           y + done * n,
                           sx + done * groups,
                           sw,
                           rows - done,
                           width,
                           n,
                           groups,
                           depth,
                           first,
                           [w](std::size_t k) { return load_block(w + k * 32); });
}
#endif

// A single-row GEMV streams directly from Panel64. For a prompt the caller
// interleaves each group once and reuses it across all input rows.
template <bool Vnni, bool Prepacked = false>
void panel32(const std::int8_t* x,
             const std::int8_t* w,
             float* y,
             const float* sx,
             const float* sw,
             std::size_t rows,
             std::size_t width,
             std::size_t n,
             std::size_t pitch,
             std::size_t groups,
             std::size_t depth,
             bool first) {
    if constexpr (Prepacked) {
#if defined(TINYINFER_HAS_AVX_VNNI)
        if constexpr (Vnni) {
            while (rows >= 4) {
                gemm4x32(x, w, y, sx, sw, width, n, groups, depth, first);
                if (rows == 4)
                    return;
                x += 4 * width;
                y += 4 * n;
                sx += 4 * groups;
                rows -= 4;
            }
        }
#endif
        rows32<Vnni, true>(x, y, sx, sw, rows, width, n, groups, depth, first, [w](std::size_t k) {
            return load_block(w + k * 32);
        });
        return;
    }
    if (rows == 1) {
        Block s{};
        for (std::size_t k = 0; k < depth; k += 4)
            accumulate<Vnni>(s, x + k, interleave(w + k * pitch, pitch));
        store(y, s, *sx, sw, first);
        return;
    }
    Block scratch[32]; // 128 K x 32 columns, private to this worker.
    for (std::size_t k = 0; k < depth; k += 4)
        scratch[k / 4] = interleave(w + k * pitch, pitch);
    rows32<Vnni, false>(
        x, y, sx, sw, rows, width, n, groups, depth, first, [&](std::size_t k) -> const Block& {
            return scratch[k / 4];
        });
}
} // namespace tinyinfer::cpu::w8a8
