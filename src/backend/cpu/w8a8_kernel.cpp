#include "matmul_internal.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#if defined(__AVX2__)
#include "w8a8_simd.h"
#endif

namespace tinyinfer::cpu {
using matmul_detail::split_columns;

void PackedMatMulRhs::preinterleave_w8a8() {
    if (preinterleaved_)
        return;
    if (layout_ != WeightLayout::Int8Panel64)
        throw std::invalid_argument("preinterleaving requires INT8 weights");
    // Each group keeps its original byte range. Full tiles are stored as
    // [K/4,32,4] in natural column order, then a compact row-major tail.
    std::int8_t scratch[quant_group * 64];
    for (std::size_t j = 0; j < columns_; j += 64) {
        const auto pitch = std::min<std::size_t>(64, columns_ - j);
        if (pitch < 32)
            break;
        for (std::size_t k = 0; k < inner_; k += group_size_) {
            const auto depth = std::min(group_size_, inner_ - k);
            if (depth % 4)
                continue;
            auto* w = quantized_.data() + j * inner_ + k * pitch;
            std::size_t c = 0;
            for (; c + 32 <= pitch; c += 32) {
                for (std::size_t t = 0; t < depth; t += 4) {
                    auto* dst = scratch + c * depth + t * 32;
#if defined(__AVX2__)
                    const auto s = w8a8::interleave(w + t * pitch + c, pitch);
                    const w8a8::Block ordered{_mm256_permute2x128_si256(s.a, s.b, 0x20),
                                              _mm256_permute2x128_si256(s.c, s.d, 0x20),
                                              _mm256_permute2x128_si256(s.a, s.b, 0x31),
                                              _mm256_permute2x128_si256(s.c, s.d, 0x31)};
                    std::memcpy(dst, &ordered, sizeof(ordered));
#else
                    for (std::size_t i = 0; i < 32; ++i)
                        for (std::size_t u = 0; u < 4; ++u)
                            dst[4 * i + u] = w[(t + u) * pitch + c + i];
#endif
                }
            }
            if (c < pitch)
                for (std::size_t t = 0; t < depth; ++t)
                    std::copy_n(
                        w + t * pitch + c, pitch - c, scratch + c * depth + t * (pitch - c));
            std::copy_n(scratch, depth * pitch, w);
        }
    }
    preinterleaved_ = true;
}

bool w8a8_kernel_available(W8A8Kernel kernel) noexcept {
    if (kernel == W8A8Kernel::Scalar || kernel == W8A8Kernel::Auto)
        return true;
#if defined(__AVX2__)
    if (kernel == W8A8Kernel::Avx2)
        return true;
    static const bool vnni = w8a8::has_vnni();
    if (kernel == W8A8Kernel::AvxVnni)
        return vnni;
#endif
    return false;
}

W8A8Kernel default_w8a8_kernel() noexcept {
    if (w8a8_kernel_available(W8A8Kernel::AvxVnni))
        return W8A8Kernel::AvxVnni;
    if (w8a8_kernel_available(W8A8Kernel::Avx2))
        return W8A8Kernel::Avx2;
    return W8A8Kernel::Scalar;
}

W8A8Workspace::W8A8Workspace(std::int64_t rows,
                             std::int64_t width,
                             std::size_t group,
                             std::shared_ptr<Allocator> allocator,
                             W8A8Kernel kernel)
    : kernel_(kernel == W8A8Kernel::Auto ? default_w8a8_kernel() : kernel), group_(group) {
    if (!w8a8_kernel_available(kernel_))
        throw std::invalid_argument("unavailable W8A8 kernel");
    if (rows <= 0 || width <= 0 || (group != 32 && group != 64 && group != 128))
        throw std::invalid_argument("invalid W8A8 workspace dimensions or group");
    const auto groups = 1 + (width - 1) / static_cast<std::int64_t>(group);
    values_ = Tensor({rows, width}, DataType::Int8, allocator);
    scales_ = Tensor({rows, groups}, DataType::Float32, allocator);
}

void W8A8Workspace::quantize(const Tensor& input, ThreadPool* batch_pool) {
    rows_ = 0; // A failed conversion cannot expose stale or partially written data.
    if (input.dtype() != DataType::Float32 || input.rank() != 2 || input.shape()[0] <= 0 ||
        input.shape()[1] <= 0 || input.shape()[0] > values_.shape()[0] ||
        input.shape()[1] > values_.shape()[1])
        throw std::invalid_argument("invalid W8A8 activation shape or dtype");
    width_ = static_cast<std::size_t>(input.shape()[1]);
    const auto step = input.strides()[1];
    const auto rows = static_cast<std::size_t>(input.shape()[0]);
    const auto groups = 1 + (width_ - 1) / group_;
    auto convert = [&](std::size_t first, std::size_t last) {
        // Packed strides follow the active matrix, not workspace capacity.
        auto* q = values_.data<std::int8_t>() + first * width_;
        auto* scale = scales_.data<float>() + first * groups;
        for (auto r = first; r < last; ++r) {
            const auto* x = input.data<float>() + r * input.strides()[0];
            for (std::size_t k = 0; k < width_; k += group_) {
                const auto end = std::min(width_, k + group_);
                float peak = 0;
                auto scan = k;
#if defined(__AVX2__)
                if (batch_pool && kernel_ != W8A8Kernel::Scalar && step == 1 && end - k >= 8) {
                    // Magnitudes are nonnegative IEEE bits. Integer max propagates
                    // every infinity and NaN, even when a later lane is finite.
                    auto peaks = _mm256_setzero_si256();
                    for (; scan + 8 <= end; scan += 8) {
                        const auto v = _mm256_castps_si256(_mm256_loadu_ps(x + scan));
                        peaks = _mm256_max_epi32(
                            peaks, _mm256_and_si256(v, _mm256_set1_epi32(0x7fffffff)));
                    }
                    auto m = _mm_max_epi32(_mm256_castsi256_si128(peaks),
                                           _mm256_extracti128_si256(peaks, 1));
                    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4e));
                    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xb1));
                    if (_mm_cvtsi128_si32(m) >= 0x7f800000)
                        throw std::invalid_argument("nonfinite W8A8 activation");
                    peak = _mm_cvtss_f32(_mm_castsi128_ps(m));
                }
#endif
                for (; scan < end; ++scan) {
                    const float v = x[scan * step];
                    if (!std::isfinite(v))
                        throw std::invalid_argument("nonfinite W8A8 activation");
                    peak = std::max(peak, std::abs(v));
                }
                const float s =
                    peak == 0 ? 1.f
                              : std::max(peak / 127.f, std::numeric_limits<float>::denorm_min());
                *scale++ = s;
                auto i = k;
#if defined(__AVX2__)
                if (kernel_ != W8A8Kernel::Scalar && step == 1) {
                    for (; i + 8 <= end; i += 8, q += 8)
                        w8a8::quantize8(x + i, s, q);
                }
#endif
                for (; i < end; ++i)
                    *q++ = static_cast<std::int8_t>(
                        std::clamp(std::round(x[i * step] / s), -127.f, 127.f));
            }
        }
    };
    if (batch_pool && batch_pool->size() > 1 && rows > 1 && input.numel() >= 65536)
        batch_pool->parallel_for(rows, convert, std::min<std::size_t>(8, input.numel() / 32768));
    else
        convert(0, rows);
    rows_ = rows;
}

void W8A8Workspace::project(const PackedMatMulRhs& rhs,
                            Tensor& output,
                            ThreadPool* pool,
                            std::size_t team,
                            W8A8Tile tile) const {
    validate_projection(rhs, output);
    // The weight-only pass did not consistently amortize on a single lane.
    if (tile == W8A8Tile::Auto)
        tile = prefill_ffn_tile(
            rows_, width_, rhs.columns(), group_, pool && pool->size() > 1 && team != 1);
    split_columns(
        pool,
        rows_,
        rhs,
        64,
        [&](std::size_t first, std::size_t last) {
            project_range(rhs, output, first, last, tile, 0, rows_);
        },
        team);
}

void W8A8Workspace::project_joint(std::initializer_list<Target> targets,
                                  ThreadPool& pool,
                                  W8A8Tile tile,
                                  bool balance) const {
    // Concatenate tile indices, never the tensors. Use the largest requested
    // team in the group, preserving the serial path for small projections.
    std::size_t tiles = 0, team = 1;
    for (const auto& t : targets) {
        validate_projection(t.weights, t.output);
        const auto n = t.weights.columns();
        const auto count = (n + 63) / 64;
        tiles += count;
        const auto requested =
            t.team ? t.team : projection_threads(pool, rows_, width_ * n * sizeof(float), count);
        team = std::max(team, std::min(requested, count));
    }
    team = std::min(team, pool.size());
    auto project_tiles =
        [&](std::size_t begin, std::size_t end, std::size_t row, std::size_t count) {
            std::size_t offset = 0;
            for (const auto& t : targets) {
                const auto n = t.weights.columns();
                const auto next = offset + (n + 63) / 64;
                if (begin < next && end > offset) {
                    const auto first = (std::max(begin, offset) - offset) * 64;
                    const auto last = std::min(n, (end - offset) * 64);
                    // Select using the full Prefill shape, even on a split panel.
                    const auto kernel = tile == W8A8Tile::Auto
                                            ? prefill_ffn_tile(rows_, width_, n, group_, team > 1)
                                            : tile;
                    project_range(t.weights, t.output, first, last, kernel, row, count);
                }
                offset = next;
            }
        };
    // Keep the common panels intact. Divide just the excess panels along
    // M when equal groups of lanes can share them without tiny row slices.
    // Each task owns complete dot products, including all K groups.
    const auto extra = tiles % team;
    const auto lanes = extra && team % extra == 0 ? team / extra : 1;
    if (balance && lanes > 1 && rows_ / lanes >= 8) {
        pool.parallel_for(
            team,
            [&](std::size_t begin, std::size_t end) {
                const auto whole = tiles / team;
                for (auto lane = begin; lane < end; ++lane) {
                    project_tiles(lane * whole, (lane + 1) * whole, 0, rows_);
                    const auto panel = tiles - extra + lane / lanes;
                    const auto part = lane % lanes;
                    const auto per = rows_ / lanes;
                    const auto row = part * per + std::min(part, rows_ % lanes);
                    project_tiles(panel, panel + 1, row, per + (part < rows_ % lanes));
                }
            },
            team);
    } else if (team == 1)
        project_tiles(0, tiles, 0, rows_);
    else
        pool.parallel_for(
            tiles,
            [&](std::size_t begin, std::size_t end) { project_tiles(begin, end, 0, rows_); },
            team);
}

void W8A8Workspace::validate_projection(const PackedMatMulRhs& rhs, const Tensor& output) const {
    if (!rows_)
        throw std::logic_error("W8A8 requires a quantized input");
    const auto n = rhs.columns();
    if ((rhs.layout() != WeightLayout::Int8Panel64 && rhs.layout() != WeightLayout::Int4K4) ||
        rhs.inner() != width_ || rhs.group_size() != group_ ||
        output.dtype() != DataType::Float32 || output.rank() != 2 || !output.is_contiguous() ||
        static_cast<std::size_t>(output.shape()[0]) != rows_ ||
        static_cast<std::size_t>(output.shape()[1]) != n)
        throw std::invalid_argument("incompatible W8A8 projection");
}

void W8A8Workspace::project_range(const PackedMatMulRhs& rhs,
                                  Tensor& output,
                                  std::size_t first,
                                  std::size_t last,
                                  W8A8Tile tile,
                                  std::size_t row_start,
                                  std::size_t row_count) const {
    const auto n = rhs.columns();
#if defined(TINYINFER_HAS_AVX_VNNI)
    using TileKernel = decltype(&w8a8::reuse_bias<4>);
    TileKernel bulk = nullptr;
    if (kernel_ == W8A8Kernel::AvxVnni && rhs.preinterleaved() &&
        rhs.layout() == WeightLayout::Int8Panel64) {
        if (tile == W8A8Tile::Mixed && group_ == 64 && rows_ >= 64)
            tile = width_ > n ? W8A8Tile::Rows5 : W8A8Tile::Rows4;
        if (tile == W8A8Tile::Rows4 && row_count >= 4)
            bulk = w8a8::reuse_bias<4>;
        if (tile == W8A8Tile::Rows5 && row_count >= 5)
            bulk = w8a8::reuse_bias<5>;
        if (tile == W8A8Tile::Rows6 && row_count >= 6)
            bulk = w8a8::reuse_bias<6>;
    }
#else
    (void)tile;
#endif
    const auto groups = 1 + (width_ - 1) / group_;
    auto* y = output.data<float>() + row_start * n;
    const auto* values = values_.data<std::int8_t>() + row_start * width_;
    const auto* scales = scales_.data<float>() + row_start * groups;
    if (rhs.layout() == WeightLayout::Int4K4) {
        for (auto j = first; j < last; j += 64) {
            for (std::size_t g = 0; g < groups; ++g) {
                const auto k = g * group_;
                const auto depth = std::min(group_, width_ - k);
                const auto* w = rhs.int4_data() + j * width_ / 2 + k * 32;
                const auto* sw = rhs.scales() + g * n + j;
                for (std::size_t r = 0; r < row_count; ++r) {
                    const auto* x = values + r * width_ + k;
                    const float sx = scales[r * groups + g];
                    auto* dst = y + r * n + j;
#if defined(__AVX2__)
                    if (kernel_ != W8A8Kernel::Scalar) {
                        if (kernel_ == W8A8Kernel::AvxVnni)
                            w8a8::gemv64_int4<true>(x, w, dst, sx, sw, depth, g == 0);
                        else
                            w8a8::gemv64_int4<false>(x, w, dst, sx, sw, depth, g == 0);
                        continue;
                    }
#endif
                    for (int c = 0; c < 64; ++c) {
                        std::int32_t sum = 0;
                        for (std::size_t t = 0; t < depth; ++t) {
                            const auto byte = w[(t / 4) * 128 + (c % 32) * 4 + t % 4];
                            const int q = ((byte >> (c < 32 ? 0 : 4)) & 15) - 8;
                            sum += x[t] * q;
                        }
                        dst[c] = (g ? dst[c] : 0.f) + float(sum) * (sx * sw[c]);
                    }
                }
            }
        }
        return;
    }
    for (auto j = first; j < last; j += 64) {
        const auto pitch = std::min<std::size_t>(64, n - j);
        const auto* panel = rhs.int8_data() + j * width_;
        for (std::size_t g = 0; g < groups; ++g) {
            const auto k = g * group_;
            const auto depth = std::min(group_, width_ - k);
            const auto* sw = rhs.scales() + g * n + j;
            const auto* sx = scales + g;
            const auto* input = values + k;
            const auto* weights = panel + k * pitch;
            const bool packed = rhs.preinterleaved() && depth % 4 == 0;
            std::size_t c = 0;
#if defined(__AVX2__)
            if (kernel_ != W8A8Kernel::Scalar && depth % 4 == 0) {
                const bool vnni = kernel_ == W8A8Kernel::AvxVnni;
                if (packed && row_count == 1 && pitch == 64) {
                    if (vnni)
                        w8a8::gemv64<true>(input, weights, y + j, *sx, sw, depth, g == 0);
                    else
                        w8a8::gemv64<false>(input, weights, y + j, *sx, sw, depth, g == 0);
                    continue;
                }
#if defined(TINYINFER_HAS_AVX_VNNI)
                if (bulk && packed && pitch == 64) {
                    for (std::size_t col : {0u, 32u})
                        bulk(input,
                             weights + col * depth,
                             y + j + col,
                             sx,
                             sw + col,
                             row_count,
                             width_,
                             n,
                             groups,
                             depth,
                             g == 0);
                    continue;
                }
#endif
                const auto kernel =
                    packed ? (vnni ? w8a8::panel32<true, true> : w8a8::panel32<false, true>)
                           : (vnni ? w8a8::panel32<true> : w8a8::panel32<false>);
                for (; c + 32 <= pitch; c += 32)
                    kernel(input,
                           weights + (packed ? c * depth : c),
                           y + j + c,
                           sx,
                           sw + c,
                           row_count,
                           width_,
                           n,
                           pitch,
                           groups,
                           depth,
                           g == 0);
            }
#endif
            if (packed) {
                for (; c + 32 <= pitch; c += 32) {
                    for (std::size_t r = 0; r < row_count; ++r) {
                        std::int32_t sums[32]{};
                        const auto* x = input + r * width_;
                        for (std::size_t t = 0; t < depth; ++t) {
                            const auto* w = weights + c * depth + (t / 4) * 128 + t % 4;
                            for (std::size_t i = 0; i < 32; ++i)
                                sums[i] += x[t] * w[4 * i];
                        }
                        auto* dst = y + r * n + j + c;
                        for (std::size_t i = 0; i < 32; ++i)
                            dst[i] =
                                (g ? dst[i] : 0.f) + float(sums[i]) * (sx[r * groups] * sw[c + i]);
                    }
                }
            }
            // A compact tail or a final group not divisible by four
            // uses the same bounded INT32 reduction as the scalar oracle.
            if (c == pitch)
                continue;
            for (std::size_t r = 0; r < row_count; ++r) {
                std::int32_t sums[64]{};
                const auto* x = input + r * width_;
                for (std::size_t t = 0; t < depth; ++t) {
                    const auto* w =
                        packed ? weights + c * depth + t * (pitch - c) : weights + t * pitch + c;
                    for (auto i = c; i < pitch; ++i)
                        sums[i] += x[t] * w[i - c];
                }
                auto* dst = y + r * n + j;
                for (auto i = c; i < pitch; ++i)
                    dst[i] = (g ? dst[i] : 0.f) + float(sums[i]) * (sx[r * groups] * sw[i]);
            }
        }
    }
}

} // namespace tinyinfer::cpu
