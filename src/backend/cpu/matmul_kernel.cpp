#include "tinyinfer/backend/cpu/matmul_kernel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#if defined(__AVX2__)
#include "w8a8_simd.h"
#endif

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace tinyinfer::cpu {
namespace {

void validate_matmul(const Tensor& lhs, const Tensor& rhs,
                     const Tensor& output) {
    if (lhs.dtype() != DataType::Float32 || rhs.dtype() != DataType::Float32 ||
        output.dtype() != DataType::Float32) {
        throw std::invalid_argument("CPU MatMul currently supports only float32 tensors");
    }
    if (lhs.rank() != 2 || rhs.rank() != 2 || output.rank() != 2) {
        throw std::invalid_argument("CPU MatMul expects rank-2 tensors");
    }
    if (lhs.shape()[1] != rhs.shape()[0]) {
        throw std::invalid_argument("CPU MatMul inner dimensions must match");
    }
    if (output.shape()[0] != lhs.shape()[0] ||
        output.shape()[1] != rhs.shape()[1]) {
        throw std::invalid_argument("CPU MatMul output shape is incorrect");
    }
    if (!output.is_contiguous()) {
        throw std::invalid_argument("CPU MatMul output must be contiguous");
    }
}

void validate_packed_matmul(const Tensor& lhs, const PackedMatMulRhs& rhs,
                            const Tensor& output) {
    if (rhs.preinterleaved()) throw std::invalid_argument("preinterleaved weights require INT8 activations");
    if (lhs.dtype() != DataType::Float32 || output.dtype() != DataType::Float32) {
        throw std::invalid_argument("CPU packed MatMul supports only float32 tensors");
    }
    if (lhs.rank() != 2 || output.rank() != 2) {
        throw std::invalid_argument("CPU packed MatMul expects rank-2 tensors");
    }
    if (static_cast<std::size_t>(lhs.shape()[1]) != rhs.inner()) {
        throw std::invalid_argument("CPU packed MatMul inner dimensions must match");
    }
    if (output.shape()[0] != lhs.shape()[0] ||
        static_cast<std::size_t>(output.shape()[1]) != rhs.columns()) {
        throw std::invalid_argument("CPU packed MatMul output shape is incorrect");
    }
    if (!output.is_contiguous()) {
        throw std::invalid_argument("CPU packed MatMul output must be contiguous");
    }
}

std::size_t simd_width() noexcept {
#if defined(__AVX2__)
    return 8;
#elif defined(__SSE2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    return 4;
#else
    return 1;
#endif
}

template <bool Fused>
void accumulate_simd_dot(float* output, const float* lhs_row,
                         std::size_t lhs_inner_stride,
                         const float* packed_rhs, std::size_t columns,
                         std::size_t column, std::size_t inner_begin,
                         std::size_t inner_end, const GemmEpilogue* epilogue,
                         std::size_t row, bool final_block) {
#if defined(__AVX2__)
    auto accumulator = _mm256_loadu_ps(output + column);
    for (auto k = inner_begin; k < inner_end; ++k) {
        const auto lhs_vector = _mm256_set1_ps(lhs_row[k * lhs_inner_stride]);
        const auto rhs_vector =
            _mm256_loadu_ps(packed_rhs + k * columns + column);
#if defined(__FMA__)
        accumulator = _mm256_fmadd_ps(lhs_vector, rhs_vector, accumulator);
#else
        accumulator = _mm256_add_ps(
            accumulator, _mm256_mul_ps(lhs_vector, rhs_vector));
#endif
    }
    if constexpr (Fused) {
        if (final_block) {
            if (epilogue->alpha() != 1.0F || epilogue->relu())
                accumulator = _mm256_mul_ps(accumulator, _mm256_set1_ps(epilogue->alpha()));
            if (epilogue->bias_layout() != GemmBiasLayout::None) {
                const auto* bias = epilogue->bias_data() + row * epilogue->row_stride();
                const auto values = epilogue->column_stride() == 0
                    ? _mm256_set1_ps(*bias) : _mm256_loadu_ps(bias + column);
                accumulator = _mm256_add_ps(accumulator, values);
            }
            // std::max(0, x) returns +0 for NaN and both signed zeros.
            if (epilogue->relu()) accumulator = _mm256_and_ps(_mm256_cmp_ps(accumulator, _mm256_set1_ps(0.0F), _CMP_GT_OQ), accumulator);
        }
    }
    _mm256_storeu_ps(output + column, accumulator);
#elif defined(__SSE2__)
    auto accumulator = _mm_loadu_ps(output + column);
    for (auto k = inner_begin; k < inner_end; ++k) {
        const auto lhs_vector = _mm_set1_ps(lhs_row[k * lhs_inner_stride]);
        const auto rhs_vector =
            _mm_loadu_ps(packed_rhs + k * columns + column);
        accumulator = _mm_add_ps(accumulator,
                                 _mm_mul_ps(lhs_vector, rhs_vector));
    }
    if constexpr (Fused) {
        if (final_block) {
            if (epilogue->alpha() != 1.0F || epilogue->relu())
                accumulator = _mm_mul_ps(accumulator, _mm_set1_ps(epilogue->alpha()));
            if (epilogue->bias_layout() != GemmBiasLayout::None) {
                const auto* bias = epilogue->bias_data() + row * epilogue->row_stride();
                const auto values = epilogue->column_stride() == 0
                    ? _mm_set1_ps(*bias) : _mm_loadu_ps(bias + column);
                accumulator = _mm_add_ps(accumulator, values);
            }
            // std::max(0, x) returns +0 for NaN and both signed zeros.
            if (epilogue->relu()) accumulator = _mm_and_ps(_mm_cmpgt_ps(accumulator, _mm_set1_ps(0.0F)), accumulator);
        }
    }
    _mm_storeu_ps(output + column, accumulator);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    auto accumulator = vld1q_f32(output + column);
    for (auto k = inner_begin; k < inner_end; ++k) {
        const auto lhs_vector = vdupq_n_f32(lhs_row[k * lhs_inner_stride]);
        const auto rhs_vector =
            vld1q_f32(packed_rhs + k * columns + column);
#if defined(__aarch64__)
        accumulator = vfmaq_f32(accumulator, rhs_vector, lhs_vector);
#else
        accumulator = vmlaq_f32(accumulator, rhs_vector, lhs_vector);
#endif
    }
    if constexpr (Fused) {
        if (final_block) {
            if (epilogue->alpha() != 1.0F || epilogue->relu())
                accumulator = vmulq_n_f32(accumulator, epilogue->alpha());
            if (epilogue->bias_layout() != GemmBiasLayout::None) {
                const auto* bias = epilogue->bias_data() + row * epilogue->row_stride();
                const auto values = epilogue->column_stride() == 0
                    ? vdupq_n_f32(*bias) : vld1q_f32(bias + column);
                accumulator = vaddq_f32(accumulator, values);
            }
            if (epilogue->relu()) accumulator = vreinterpretq_f32_u32(vandq_u32(
                vcgtq_f32(accumulator, vdupq_n_f32(0.0F)), vreinterpretq_u32_f32(accumulator)));
        }
    }
    vst1q_f32(output + column, accumulator);
#else
    (void)output;
    (void)lhs_row;
    (void)lhs_inner_stride;
    (void)packed_rhs;
    (void)columns;
    (void)column;
    (void)inner_begin;
    (void)inner_end;
    (void)epilogue;
    (void)row;
    (void)final_block;
#endif
}

}  // namespace

PackedMatMulRhs::PackedMatMulRhs(const Tensor& rhs)
    : PackedMatMulRhs(rhs, false) {}

PackedMatMulRhs::PackedMatMulRhs(const Tensor& rhs, bool transpose, WeightLayout layout,
                                 std::size_t group_size) {
    if (rhs.dtype() != DataType::Float32 || rhs.rank() != 2) {
        throw std::invalid_argument(
            "PackedMatMulRhs expects a rank-2 float32 tensor");
    }
    inner_ = static_cast<std::size_t>(rhs.shape()[transpose ? 1 : 0]);
    columns_ = static_cast<std::size_t>(rhs.shape()[transpose ? 0 : 1]);
    const auto* source = rhs.data<float>();
    const auto inner_stride = static_cast<std::size_t>(rhs.strides()[transpose ? 1 : 0]);
    const auto column_stride = static_cast<std::size_t>(rhs.strides()[transpose ? 0 : 1]);
    const bool int4 = layout == WeightLayout::Int4K4;
    if (int4 || layout == WeightLayout::Int8Panel64) {
        if (int4 && (!inner_ || !columns_ || inner_ % 4 || columns_ % 64))
            throw std::invalid_argument("Int4K4 requires nonempty K multiple of 4, N multiple of 64");
        const float bound = int4 ? 7.f : 127.f;
        if (group_size != 32 && group_size != 64 && group_size != 128)
            throw std::invalid_argument("quantization group size must be 32, 64 or 128");
        group_size_ = group_size;
        layout_ = layout;
        if (!inner_ || !columns_) return;
        if (int4) {
            nibbles_.resize(inner_ * columns_ / 2);
            preinterleaved_ = true;
        } else quantized_.resize(inner_ * columns_);
        scales_.resize((1 + (inner_ - 1) / group_size) * columns_);
        for (std::size_t j = 0; j < columns_; j += 64) {
            const auto width = std::min<std::size_t>(64, columns_ - j);
            for (std::size_t k = 0; k < inner_; k += group_size) {
                const auto depth = std::min(group_size, inner_ - k);
                auto* scale = scales_.data() + k / group_size * columns_ + j;
                const auto offset = j * inner_ + k * width;
                const auto* src = source + k * inner_stride + j * column_stride;
                for (std::size_t r = 0; r < depth; ++r) {
                    for (std::size_t c = 0; c < width; ++c) {
                        const float value = src[r * inner_stride + c * column_stride];
                        if (!std::isfinite(value)) throw std::invalid_argument("non-finite quantized weight");
                        scale[c] = std::max(scale[c], std::abs(value));
                    }
                }
                for (std::size_t c = 0; c < width; ++c)
                    scale[c] = scale[c] == 0 ? 1.f :
                        std::max(scale[c] / bound, std::numeric_limits<float>::denorm_min());
                for (std::size_t r = 0; r < depth; ++r) {
                    for (std::size_t c = 0; c < width; ++c) {
                        const auto q = std::round(src[r * inner_stride + c * column_stride] / scale[c]);
                        const auto code = static_cast<std::int8_t>(std::clamp(q, -bound, bound));
                        if (int4) {
                            // [K/4,32,4], pairing c and c+32 for one vector load.
                            const auto index = offset/2 + (r/4)*128 + (c%32)*4 + r%4;
                            nibbles_[index] |= static_cast<std::uint8_t>((code + 8) << (c < 32 ? 0 : 4));
                        } else quantized_[offset + r * width + c] = code;
                    }
                }
            }
        }
        return;
    }
    data_.resize(inner_ * columns_);
    if (layout == WeightLayout::Panel64 && inner_ && columns_ && columns_ % 64 == 0) {
        layout_ = layout;
        for (std::size_t j = 0; j < columns_; j += 64) {
            for (std::size_t k = 0; k < inner_; ++k) {
                const auto* src = source + k * inner_stride + j * column_stride;
                auto* dst = data_.data() + j * inner_ + k * 64;
                if (column_stride == 1) std::copy_n(src, 64, dst);
                else for (std::size_t i = 0; i < 64; ++i) dst[i] = src[i * column_stride];
            }
        }
        return;
    }
    for (std::size_t inner = 0; inner < inner_; ++inner) {
        for (std::size_t column = 0; column < columns_; ++column) {
            data_[inner * columns_ + column] =
                source[inner * inner_stride + column * column_stride];
        }
    }
}

void matmul_reference(const Tensor& lhs, const Tensor& rhs, Tensor& output) {
    validate_matmul(lhs, rhs, output);
    const auto rows = static_cast<std::size_t>(lhs.shape()[0]);
    const auto inner = static_cast<std::size_t>(lhs.shape()[1]);
    const auto columns = static_cast<std::size_t>(rhs.shape()[1]);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float sum = 0.0F;
            for (std::size_t k = 0; k < inner; ++k) {
                sum += lhs.at({static_cast<std::int64_t>(row),
                               static_cast<std::int64_t>(k)}) *
                       rhs.at({static_cast<std::int64_t>(k),
                               static_cast<std::int64_t>(column)});
            }
            output.at(row * columns + column) = sum;
        }
    }
}

void matmul_strided(const Tensor& lhs, const Tensor& rhs, Tensor& output) {
    validate_matmul(lhs, rhs, output);
    const auto rows = static_cast<std::size_t>(lhs.shape()[0]);
    const auto inner = static_cast<std::size_t>(lhs.shape()[1]);
    const auto columns = static_cast<std::size_t>(rhs.shape()[1]);
    const auto lhs_row_stride = static_cast<std::size_t>(lhs.strides()[0]);
    const auto lhs_inner_stride = static_cast<std::size_t>(lhs.strides()[1]);
    const auto rhs_inner_stride = static_cast<std::size_t>(rhs.strides()[0]);
    const auto rhs_column_stride = static_cast<std::size_t>(rhs.strides()[1]);
    const auto* lhs_data = lhs.data<float>();
    const auto* rhs_data = rhs.data<float>();
    auto* output_data = output.data<float>();

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float sum = 0.0F;
            for (std::size_t k = 0; k < inner; ++k) {
                sum += lhs_data[row * lhs_row_stride + k * lhs_inner_stride] *
                       rhs_data[k * rhs_inner_stride +
                                column * rhs_column_stride];
            }
            output_data[row * columns + column] = sum;
        }
    }
}

void matmul_blocked(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                    MatMulBlockSize block_size) {
    validate_matmul(lhs, rhs, output);
    if (block_size.rows == 0 || block_size.columns == 0 ||
        block_size.inner == 0) {
        throw std::invalid_argument("CPU MatMul block dimensions must be positive");
    }

    const auto rows = static_cast<std::size_t>(lhs.shape()[0]);
    const auto inner = static_cast<std::size_t>(lhs.shape()[1]);
    const auto columns = static_cast<std::size_t>(rhs.shape()[1]);
    const auto lhs_row_stride = static_cast<std::size_t>(lhs.strides()[0]);
    const auto lhs_inner_stride = static_cast<std::size_t>(lhs.strides()[1]);
    const auto rhs_inner_stride = static_cast<std::size_t>(rhs.strides()[0]);
    const auto rhs_column_stride = static_cast<std::size_t>(rhs.strides()[1]);
    const auto* lhs_data = lhs.data<float>();
    const auto* rhs_data = rhs.data<float>();
    auto* output_data = output.data<float>();
    if (output.numel() > 0) {
        std::fill(output_data, output_data + output.numel(), 0.0F);
    }

    for (std::size_t row_block = 0; row_block < rows;
         row_block += block_size.rows) {
        const auto row_end = std::min(row_block + block_size.rows, rows);
        for (std::size_t column_block = 0; column_block < columns;
             column_block += block_size.columns) {
            const auto column_end =
                std::min(column_block + block_size.columns, columns);
            for (std::size_t inner_block = 0; inner_block < inner;
                 inner_block += block_size.inner) {
                const auto inner_end =
                    std::min(inner_block + block_size.inner, inner);
                for (std::size_t row = row_block; row < row_end; ++row) {
                    for (std::size_t k = inner_block; k < inner_end; ++k) {
                        const auto lhs_value =
                            lhs_data[row * lhs_row_stride + k * lhs_inner_stride];
                        for (std::size_t column = column_block;
                             column < column_end; ++column) {
                            output_data[row * columns + column] +=
                                lhs_value *
                                rhs_data[k * rhs_inner_stride +
                                         column * rhs_column_stride];
                        }
                    }
                }
            }
        }
    }
}

std::size_t projection_threads(const ThreadPool& pool, std::size_t rows,
                               std::size_t weight_bytes, std::size_t column_tiles) noexcept {
    constexpr std::size_t grain = 512 * 1024;
    if (!rows || column_tiles < 2) return 1;
    const auto available = std::min(pool.size(), column_tiles);
    // Long prompts reuse each weight many times. Even a narrow KV
    // projection can amortize a dispatch at this point.
    if (pool.policy() == ThreadPolicy::Hybrid && rows >= 16 && weight_bytes >= grain / 2)
        return std::min({available, std::size_t{16}, weight_bytes / (grain / 8)});
    if (weight_bytes < grain) return 1;
    if (pool.policy() == ThreadPolicy::Fixed) return available;

    // P9.5: large vocabulary GEMV saturates later than decode FFN.
    // Work per weight increases with prompt rows. Cap the multiplier
    // before computing the grain to keep the arithmetic bounded.
    const std::size_t limit = rows == 1 ? (weight_bytes >= 32 * 1024 * 1024 ? 12 : 4)
                                        : (rows <= 4 ? 4 : 16);
    const auto bytes_per_thread = grain / std::min<std::size_t>(rows, 8);
    return std::min({available, limit, weight_bytes / bytes_per_thread});
}

namespace {
template <class Fn>
void split_columns(ThreadPool* pool, std::size_t rows, const PackedMatMulRhs& rhs,
                   std::size_t tile, Fn fn, std::size_t requested = 0) {
    const auto n = rhs.columns();
    if (!pool || pool->size() == 1 || n <= tile) return fn(0, n);
    const auto tiles = 1 + (n - 1) / tile;
    // INT8 reduces traffic but still performs the full FP32 MAC count.
    const auto team = requested ? std::min({requested, pool->size(), tiles}) :
        projection_threads(*pool, rows, rhs.inner() * n * sizeof(float), tiles);
    if (team == 1) return fn(0, n);
    // Claim independent tiles on demand so faster cores can take extra
    // columns. No reduction crosses a worker boundary.
    if (pool->policy() == ThreadPolicy::Hybrid && rows >= 16) {
        std::atomic<std::size_t> next{0};
        pool->parallel_for(team, [&](std::size_t, std::size_t) {
            for (;;) {
                const auto index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= tiles) break;
                fn(index * tile, index + 1 == tiles ? n : (index + 1) * tile);
            }
        }, team);
        return;
    }
    pool->parallel_for(tiles, [&](std::size_t begin, std::size_t end) {
        fn(begin * tile, end == tiles ? n : end * tile);
    }, team);
}

void project_int8(const Tensor& lhs, const PackedMatMulRhs& rhs, Tensor& output, ThreadPool* pool);

template <bool Fused>
void run_packed(const Tensor& lhs, const PackedMatMulRhs& rhs,
                Tensor& output, MatMulBlockSize block_size, const GemmEpilogue* epilogue,
                ThreadPool* pool = nullptr) {
    validate_packed_matmul(lhs, rhs, output);
    if (block_size.rows == 0 || block_size.columns == 0 ||
        block_size.inner == 0) {
        throw std::invalid_argument("CPU MatMul block dimensions must be positive");
    }

    const auto rows = static_cast<std::size_t>(lhs.shape()[0]);
    const auto inner = rhs.inner();
    const auto columns = rhs.columns();
    const auto lhs_row_stride = static_cast<std::size_t>(lhs.strides()[0]);
    const auto lhs_inner_stride = static_cast<std::size_t>(lhs.strides()[1]);
    const auto* lhs_data = lhs.data<float>();
    if (rhs.layout() == WeightLayout::Int8Panel64) {
        project_int8(lhs, rhs, output, pool);
        if constexpr (Fused) apply_gemm_epilogue(output, *epilogue);
        return;
    }
    const auto pitch = rhs.row_stride();
    auto* output_data = output.data<float>();
    if (output.numel() > 0) {
        std::fill(output_data, output_data + output.numel(), 0.0F);
    }
    // Avoid forming row pointers from null storage for a zero-K product.
    if (rows == 0 || inner == 0 || columns == 0) {
        if constexpr (Fused) apply_gemm_epilogue(output, *epilogue);
        return;
    }

    split_columns(pool, rows, rhs, block_size.columns, [&](std::size_t first, std::size_t last) {
        for (std::size_t row_block = 0; row_block < rows;
             row_block += block_size.rows) {
            const auto row_end = std::min(row_block + block_size.rows, rows);
            for (std::size_t column_block = first; column_block < last;) {
                // A user-defined block may straddle two physical panels.
                auto column_end = column_block + std::min(block_size.columns, last - column_block);
                const auto* rhs_data = rhs.data();
                if (rhs.layout() == WeightLayout::Panel64) {
                    // accumulate_simd_dot adds the logical column offset.
                    rhs_data = rhs.column_data(column_block) - column_block;
                    column_end = std::min(column_end, column_block / 64 * 64 + 64);
                }
                for (std::size_t inner_block = 0; inner_block < inner;
                     inner_block += block_size.inner) {
                    const auto inner_end =
                        std::min(inner_block + block_size.inner, inner);
                    for (std::size_t row = row_block; row < row_end; ++row) {
                        const auto* lhs_row = lhs_data + row * lhs_row_stride;
                        auto* output_row = output_data + row * columns;
                        auto column = column_block;
                        const auto width = simd_width();
                        if (width > 1) {
                            for (; column + width <= column_end; column += width) {
                                accumulate_simd_dot<Fused>(
                                    output_row, lhs_row, lhs_inner_stride,
                                    rhs_data, pitch, column, inner_block,
                                    inner_end, epilogue, row, inner_end == inner);
                            }
                        }
                        for (; column < column_end; ++column) {
                            auto sum = output_row[column];
                            for (std::size_t k = inner_block; k < inner_end; ++k) {
                                sum += lhs_row[k * lhs_inner_stride] *
                                       rhs_data[k * pitch + column];
                            }
                            if constexpr (Fused) {
                                if (inner_end == inner) sum = epilogue->finish(sum, row, column);
                            }
                            output_row[column] = sum;
                        }
                    }
                }
                column_block = column_end;
            }
        }
    });
}

} // namespace

void matmul_packed_simd(const Tensor& lhs, const PackedMatMulRhs& rhs,
                        Tensor& output, MatMulBlockSize block_size, ThreadPool* pool) {
    run_packed<false>(lhs, rhs, output, block_size, nullptr, pool);
}

void matmul_packed_gemm(const Tensor& lhs, const PackedMatMulRhs& rhs,
                        Tensor& output, const GemmEpilogue& epilogue,
                        MatMulBlockSize block_size) {
    epilogue.validate(output);
    if (epilogue.is_identity()) {
        // There is nothing to fuse. Use the identical arithmetic kernel as
        // Legacy, removing final-K/descriptor checks from every output tile.
        matmul_packed_simd(lhs, rhs, output, block_size);
        return;
    }
    if (!epilogue.supports_fusion()) {
        matmul_packed_simd(lhs, rhs, output, block_size);
        apply_gemm_epilogue(output, epilogue);
        return;
    }
    run_packed<true>(lhs, rhs, output, block_size, &epilogue);
}

#if defined(__AVX2__)
namespace {
inline __m256 load_weights(const float* w) { return _mm256_loadu_ps(w); }
template<class Weight>
inline __m256 packed_mac(__m256 x, __m256 w, __m256 sum) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(x, w, sum);
#else
#if defined(TINYINFER_MSVC_INT8_FMA)
    if constexpr (std::is_same_v<Weight, std::int8_t>) return _mm256_fmadd_ps(x, w, sum);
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
        if (!first) sum = _mm256_add_ps(_mm256_loadu_ps(out), sum);
    }
    _mm256_storeu_ps(out, sum);
}

// One pair of weight vectors feeds up to six rows. Keep each dot product
// independent so register blocking never changes the reduction order.
template <int Rows, class Weight>
void prefill_tile(const float* x, std::size_t stride, const Weight* w,
                  std::size_t pitch, float* y, std::size_t n, std::size_t depth, bool first,
                  const float* scales = nullptr) {
    auto load = [first, scales](const float* p) {
        return first || scales ? _mm256_setzero_ps() : _mm256_loadu_ps(p);
    };
    auto a0 = load(y), a1 = load(y + 8);
    __m256 b0, b1, c0, c1, d0, d1, e0, e1, f0, f1;
    if constexpr (Rows >= 2) { b0 = load(y + n); b1 = load(y + n + 8); }
    if constexpr (Rows >= 3) { c0 = load(y + 2*n); c1 = load(y + 2*n + 8); }
    if constexpr (Rows >= 4) { d0 = load(y + 3*n); d1 = load(y + 3*n + 8); }
    if constexpr (Rows >= 5) { e0 = load(y + 4*n); e1 = load(y + 4*n + 8); }
    if constexpr (Rows >= 6) { f0 = load(y + 5*n); f1 = load(y + 5*n + 8); }
    for (std::size_t k = 0; k < depth; ++k) {
        const auto lo = load_weights(w + k*pitch);
        const auto hi = load_weights(w + k*pitch + 8);
        auto update = [&](float scalar, __m256& left, __m256& right) {
            const auto v = _mm256_set1_ps(scalar);
            left = packed_mac<Weight>(v, lo, left);
            right = packed_mac<Weight>(v, hi, right);
        };
        update(x[k], a0, a1);
        if constexpr (Rows >= 2) update(x[stride + k], b0, b1);
        if constexpr (Rows >= 3) update(x[2*stride + k], c0, c1);
        if constexpr (Rows >= 4) update(x[3*stride + k], d0, d1);
        if constexpr (Rows >= 5) update(x[4*stride + k], e0, e1);
        if constexpr (Rows >= 6) update(x[5*stride + k], f0, f1);
    }
    auto store = [scales, first](float* p, __m256 lo, __m256 hi) {
        store_group(p, lo, scales, first);
        store_group(p + 8, hi, scales ? scales + 8 : nullptr, first);
    };
    store(y, a0, a1);
    if constexpr (Rows >= 2) store(y + n, b0, b1);
    if constexpr (Rows >= 3) store(y + 2*n, c0, c1);
    if constexpr (Rows >= 4) store(y + 3*n, d0, d1);
    if constexpr (Rows >= 5) store(y + 4*n, e0, e1);
    if constexpr (Rows >= 6) store(y + 5*n, f0, f1);
}
}  // namespace
#endif

void prefill_packed_simd(const Tensor& lhs, const PackedMatMulRhs& rhs, Tensor& output,
                         bool optimize_short, ThreadPool* pool) {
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
                        const auto* w = rhs.column_data(col) + k*pitch;
                        std::size_t row = 0;
                        for (; row + 4 <= m; row += 4)
                            prefill_tile<4>(x + row*stride + k, stride, w, pitch, y + row*n + col, n, depth, k == 0);
                        if (row == m) continue;
                        const auto* tail = x + row*stride + k;
                        auto* dst = y + row*n + col;
                        switch (m - row) {
                            case 1: prefill_tile<1>(tail, stride, w, pitch, dst, n, depth, k == 0); break;
                            case 2: prefill_tile<2>(tail, stride, w, pitch, dst, n, depth, k == 0); break;
                            case 3: prefill_tile<3>(tail, stride, w, pitch, dst, n, depth, k == 0); break;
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
template<class Weight>
void gemv_panel64(const float* x, std::size_t stride, const Weight* w,
                  std::size_t inner, float* y, const float* scales = nullptr, bool first = true) {
    auto a = _mm256_setzero_ps();
    auto b = a, c = a, d = a, e = a, f = a, g = a, h = a;
    for (std::size_t k = 0; k < inner; ++k, w += 64) {
        const auto v = _mm256_set1_ps(x[k * stride]);
        auto update = [v](__m256 sum, const Weight* weights) {
            const auto values = load_weights(weights);
            return packed_mac<Weight>(v, values, sum);
        };
        a = update(a, w);      b = update(b, w + 8);
        c = update(c, w + 16); d = update(d, w + 24);
        e = update(e, w + 32); f = update(f, w + 40);
        g = update(g, w + 48); h = update(h, w + 56);
    }
    auto store = [&](int offset, __m256 sum) {
        store_group(y + offset, sum, scales ? scales + offset : nullptr, first);
    };
    store(0, a);  store(8, b);
    store(16, c); store(24, d);
    store(32, e); store(40, f);
    store(48, g); store(56, h);
}
}  // namespace
#endif

namespace {
void project_int8(const Tensor& lhs, const PackedMatMulRhs& rhs, Tensor& output, ThreadPool* pool) {
    const auto group = rhs.group_size();
    const auto m = static_cast<std::size_t>(lhs.shape()[0]);
    const auto n = rhs.columns(), inner = rhs.inner();
    if (!m || !n) return;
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
                        prefill_tile<rows>(input + r*stride, stride, w, pitch, y + r*n + j, n, depth, k == 0, scale);
                    if (r == m) continue;
                    const auto* tail = input + r*stride;
                    auto* dst = y + r*n + j;
                    switch (m - r) {
                        case 1: prefill_tile<1>(tail, stride, w, pitch, dst, n, depth, k == 0, scale); break;
                        case 2: prefill_tile<2>(tail, stride, w, pitch, dst, n, depth, k == 0, scale); break;
                        case 3: prefill_tile<3>(tail, stride, w, pitch, dst, n, depth, k == 0, scale); break;
                        case 4: prefill_tile<4>(tail, stride, w, pitch, dst, n, depth, k == 0, scale); break;
                        case 5: prefill_tile<5>(tail, stride, w, pitch, dst, n, depth, k == 0, scale); break;
                    }
                    continue;
                }
                // Compact panels can end anywhere within a cache line.
                // Never widen a load across the final eight signed bytes.
                for (; scalar_begin + 8 <= width; scalar_begin += 8) {
                    for (std::size_t r = 0; r < m; ++r) {
                        auto sum = _mm256_setzero_ps();
                        for (std::size_t t = 0; t < depth; ++t) {
                            const auto v = _mm256_set1_ps(input[r*stride + t*step]);
                            sum = packed_mac<std::int8_t>(v, load_weights(w + t*pitch + scalar_begin), sum);
                        }
                        store_group(y + r*n + j + scalar_begin, sum, scale + scalar_begin, k == 0);
                    }
                }
#endif
                // Last 0..7 columns, or the complete tile on portable builds.
                for (std::size_t r = 0; r < m; ++r) {
                    for (std::size_t c = scalar_begin; c < width; ++c) {
                        float sum = 0;
                        for (std::size_t t = 0; t < depth; ++t)
                            sum += input[r * stride + t * step] * w[t * pitch + c];
                        auto& out = y[r*n + j + c];
                        out = (k ? out : 0.f) + sum * scale[c];
                    }
                }
            }
        }
    });
}
}  // namespace

void PackedMatMulRhs::preinterleave_w8a8() {
    if (preinterleaved_) return;
    if (layout_ != WeightLayout::Int8Panel64)
        throw std::invalid_argument("preinterleaving requires INT8 weights");
    // Each group keeps its original byte range. Full tiles are stored as
    // [K/4,32,4] in natural column order, then a compact row-major tail.
    std::int8_t scratch[quant_group * 64];
    for (std::size_t j = 0; j < columns_; j += 64) {
        const auto pitch = std::min<std::size_t>(64, columns_ - j);
        if (pitch < 32) break;
        for (std::size_t k = 0; k < inner_; k += group_size_) {
            const auto depth = std::min(group_size_, inner_ - k);
            if (depth % 4) continue;
            auto* w = quantized_.data() + j*inner_ + k*pitch;
            std::size_t c = 0;
            for (; c + 32 <= pitch; c += 32) {
                for (std::size_t t = 0; t < depth; t += 4) {
                    auto* dst = scratch + c*depth + t*32;
#if defined(__AVX2__)
                    const auto s = w8a8::interleave(w + t*pitch + c, pitch);
                    const w8a8::Block ordered{
                        _mm256_permute2x128_si256(s.a,s.b,0x20), _mm256_permute2x128_si256(s.c,s.d,0x20),
                        _mm256_permute2x128_si256(s.a,s.b,0x31), _mm256_permute2x128_si256(s.c,s.d,0x31)};
                    std::memcpy(dst, &ordered, sizeof(ordered));
#else
                    for (std::size_t i = 0; i < 32; ++i)
                        for (std::size_t u = 0; u < 4; ++u)
                            dst[4*i + u] = w[(t+u)*pitch + c+i];
#endif
                }
            }
            if (c < pitch)
                for (std::size_t t = 0; t < depth; ++t)
                    std::copy_n(w + t*pitch + c, pitch-c, scratch + c*depth + t*(pitch-c));
            std::copy_n(scratch, depth*pitch, w);
        }
    }
    preinterleaved_ = true;
}

bool w8a8_kernel_available(W8A8Kernel kernel) noexcept {
    if (kernel == W8A8Kernel::Scalar || kernel == W8A8Kernel::Auto) return true;
#if defined(__AVX2__)
    if (kernel == W8A8Kernel::Avx2) return true;
    static const bool vnni = w8a8::has_vnni();
    if (kernel == W8A8Kernel::AvxVnni) return vnni;
#endif
    return false;
}

W8A8Kernel default_w8a8_kernel() noexcept {
    if (w8a8_kernel_available(W8A8Kernel::AvxVnni)) return W8A8Kernel::AvxVnni;
    if (w8a8_kernel_available(W8A8Kernel::Avx2)) return W8A8Kernel::Avx2;
    return W8A8Kernel::Scalar;
}

W8A8Workspace::W8A8Workspace(std::int64_t rows, std::int64_t width, std::size_t group,
                             std::shared_ptr<Allocator> allocator, W8A8Kernel kernel)
    : kernel_(kernel == W8A8Kernel::Auto ? default_w8a8_kernel() : kernel), group_(group) {
    if (!w8a8_kernel_available(kernel_)) throw std::invalid_argument("unavailable W8A8 kernel");
    if (rows <= 0 || width <= 0 || (group != 32 && group != 64 && group != 128))
        throw std::invalid_argument("invalid W8A8 workspace dimensions or group");
    const auto groups = 1 + (width - 1) / static_cast<std::int64_t>(group);
    values_ = Tensor({rows, width}, DataType::Int8, allocator);
    scales_ = Tensor({rows, groups}, DataType::Float32, allocator);
}

void W8A8Workspace::quantize(const Tensor& input, ThreadPool* batch_pool) {
    rows_ = 0;  // A failed conversion cannot expose stale or partially written data.
    if (input.dtype() != DataType::Float32 || input.rank() != 2 ||
        input.shape()[0] <= 0 || input.shape()[1] <= 0 ||
        input.shape()[0] > values_.shape()[0] || input.shape()[1] > values_.shape()[1])
        throw std::invalid_argument("invalid W8A8 activation shape or dtype");
    width_ = static_cast<std::size_t>(input.shape()[1]);
    const auto step = input.strides()[1];
    const auto rows = static_cast<std::size_t>(input.shape()[0]);
    const auto groups = 1 + (width_-1)/group_;
    auto convert = [&](std::size_t first, std::size_t last) {
        // Packed strides follow the active matrix, not workspace capacity.
        auto* q = values_.data<std::int8_t>() + first*width_;
        auto* scale = scales_.data<float>() + first*groups;
        for (auto r = first; r < last; ++r) {
            const auto* x = input.data<float>() + r * input.strides()[0];
            for (std::size_t k = 0; k < width_; k += group_) {
                const auto end = std::min(width_, k + group_);
                float peak = 0;
                auto scan = k;
#if defined(__AVX2__)
                if (batch_pool && kernel_ != W8A8Kernel::Scalar && step == 1 && end-k >= 8) {
                    // Magnitudes are nonnegative IEEE bits. Integer max propagates
                    // every infinity and NaN, even when a later lane is finite.
                    auto peaks = _mm256_setzero_si256();
                    for (; scan+8<=end; scan+=8) {
                        const auto v = _mm256_castps_si256(_mm256_loadu_ps(x+scan));
                        peaks = _mm256_max_epi32(peaks, _mm256_and_si256(v, _mm256_set1_epi32(0x7fffffff)));
                    }
                    auto m = _mm_max_epi32(_mm256_castsi256_si128(peaks), _mm256_extracti128_si256(peaks,1));
                    m = _mm_max_epi32(m, _mm_shuffle_epi32(m,0x4e));
                    m = _mm_max_epi32(m, _mm_shuffle_epi32(m,0xb1));
                    if (_mm_cvtsi128_si32(m) >= 0x7f800000)
                        throw std::invalid_argument("nonfinite W8A8 activation");
                    peak = _mm_cvtss_f32(_mm_castsi128_ps(m));
                }
#endif
                for (; scan < end; ++scan) {
                    const float v = x[scan*step];
                    if (!std::isfinite(v)) throw std::invalid_argument("nonfinite W8A8 activation");
                    peak = std::max(peak, std::abs(v));
                }
                const float s = peak == 0 ? 1.f :
                    std::max(peak / 127.f, std::numeric_limits<float>::denorm_min());
                *scale++ = s;
                auto i = k;
#if defined(__AVX2__)
                if (kernel_ != W8A8Kernel::Scalar && step == 1) {
                    for (; i + 8 <= end; i += 8, q += 8) w8a8::quantize8(x + i, s, q);
                }
#endif
                for (; i < end; ++i)
                    *q++ = static_cast<std::int8_t>(std::clamp(std::round(x[i*step] / s), -127.f, 127.f));
            }
        }
    };
    if (batch_pool && batch_pool->size()>1 && rows>1 && input.numel()>=65536)
        batch_pool->parallel_for(rows,convert,std::min<std::size_t>(8,input.numel()/32768));
    else convert(0,rows);
    rows_ = rows;
}

void W8A8Workspace::project(const PackedMatMulRhs& rhs, Tensor& output, ThreadPool* pool,
                            std::size_t team, W8A8Tile tile) const {
    validate_projection(rhs, output);
    // The weight-only pass did not consistently amortize on a single lane.
    if (tile==W8A8Tile::Auto)
        tile=prefill_ffn_tile(rows_,width_,rhs.columns(),group_,pool && pool->size()>1 && team!=1);
    split_columns(pool, rows_, rhs, 64, [&](std::size_t first, std::size_t last) {
        project_range(rhs, output, first, last, tile, 0, rows_);
    }, team);
}

void W8A8Workspace::project_joint(std::initializer_list<Target> targets, ThreadPool& pool,
                                   W8A8Tile tile, bool balance) const {
    // Concatenate tile indices, never the tensors. Use the largest requested
    // team in the group, preserving the serial path for small projections.
    std::size_t tiles = 0, team = 1;
    for (const auto& t : targets) {
        validate_projection(t.weights, t.output);
        const auto n = t.weights.columns();
        const auto count = (n + 63) / 64;
        tiles += count;
        const auto requested = t.team ? t.team :
            projection_threads(pool, rows_, width_ * n * sizeof(float), count);
        team = std::max(team, std::min(requested, count));
    }
    team = std::min(team,pool.size());
    auto project_tiles = [&](std::size_t begin, std::size_t end, std::size_t row, std::size_t count) {
        std::size_t offset = 0;
        for (const auto& t : targets) {
            const auto n = t.weights.columns();
            const auto next = offset + (n + 63) / 64;
            if (begin < next && end > offset) {
                const auto first = (std::max(begin, offset) - offset) * 64;
                const auto last = std::min(n, (end - offset) * 64);
                // Select using the full Prefill shape, even on a split panel.
                const auto kernel = tile==W8A8Tile::Auto
                    ? prefill_ffn_tile(rows_,width_,n,group_,team>1) : tile;
                project_range(t.weights,t.output,first,last,kernel,row,count);
            }
            offset = next;
        }
    };
    // Keep the common panels intact. Divide just the excess panels along
    // M when equal groups of lanes can share them without tiny row slices.
    // Each task owns complete dot products, including all K groups.
    const auto extra = tiles % team;
    const auto lanes = extra && team%extra==0 ? team/extra : 1;
    if (balance && lanes>1 && rows_/lanes>=8) {
        pool.parallel_for(team,[&](std::size_t begin, std::size_t end) {
            const auto whole = tiles/team;
            for (auto lane=begin; lane<end; ++lane) {
                project_tiles(lane*whole,(lane+1)*whole,0,rows_);
                const auto panel = tiles-extra+lane/lanes;
                const auto part = lane%lanes;
                const auto per = rows_/lanes;
                const auto row = part*per+std::min(part,rows_%lanes);
                project_tiles(panel,panel+1,row,per+(part<rows_%lanes));
            }
        },team);
    } else if (team==1) project_tiles(0,tiles,0,rows_);
    else pool.parallel_for(tiles,[&](std::size_t begin, std::size_t end) {
        project_tiles(begin,end,0,rows_);
    },team);
}

void W8A8Workspace::validate_projection(const PackedMatMulRhs& rhs, const Tensor& output) const {
    if (!rows_) throw std::logic_error("W8A8 requires a quantized input");
    const auto n = rhs.columns();
    if ((rhs.layout() != WeightLayout::Int8Panel64 && rhs.layout() != WeightLayout::Int4K4) ||
        rhs.inner() != width_ ||
        rhs.group_size() != group_ || output.dtype() != DataType::Float32 ||
        output.rank() != 2 || !output.is_contiguous() ||
        static_cast<std::size_t>(output.shape()[0]) != rows_ ||
        static_cast<std::size_t>(output.shape()[1]) != n)
        throw std::invalid_argument("incompatible W8A8 projection");
}

void W8A8Workspace::project_range(const PackedMatMulRhs& rhs, Tensor& output,
                                   std::size_t first, std::size_t last, W8A8Tile tile,
                                   std::size_t row_start, std::size_t row_count) const {
    const auto n = rhs.columns();
#if defined(TINYINFER_HAS_AVX_VNNI)
    using TileKernel = decltype(&w8a8::reuse_bias<4>);
    TileKernel bulk = nullptr;
    if (kernel_==W8A8Kernel::AvxVnni && rhs.preinterleaved() && rhs.layout()==WeightLayout::Int8Panel64) {
        if (tile==W8A8Tile::Mixed && group_==64 && rows_>=64)
            tile=width_>n ? W8A8Tile::Rows5 : W8A8Tile::Rows4;
        if (tile==W8A8Tile::Rows4 && row_count>=4) bulk=w8a8::reuse_bias<4>;
        if (tile==W8A8Tile::Rows5 && row_count>=5) bulk=w8a8::reuse_bias<5>;
        if (tile==W8A8Tile::Rows6 && row_count>=6) bulk=w8a8::reuse_bias<6>;
    }
#else
    (void)tile;
#endif
    const auto groups = 1 + (width_ - 1) / group_;
    auto* y = output.data<float>() + row_start*n;
    const auto* values = values_.data<std::int8_t>() + row_start*width_;
    const auto* scales = scales_.data<float>() + row_start*groups;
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
                        else w8a8::gemv64_int4<false>(x, w, dst, sx, sw, depth, g == 0);
                        continue;
                    }
#endif
                    for (int c = 0; c < 64; ++c) {
                        std::int32_t sum = 0;
                        for (std::size_t t = 0; t < depth; ++t) {
                            const auto byte = w[(t/4)*128 + (c%32)*4 + t%4];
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
        const auto* panel = rhs.int8_data() + j*width_;
        for (std::size_t g = 0; g < groups; ++g) {
            const auto k = g*group_;
            const auto depth = std::min(group_, width_ - k);
            const auto* sw = rhs.scales() + g*n + j;
            const auto* sx = scales + g;
            const auto* input = values + k;
            const auto* weights = panel + k*pitch;
            const bool packed = rhs.preinterleaved() && depth % 4 == 0;
            std::size_t c = 0;
#if defined(__AVX2__)
            if (kernel_ != W8A8Kernel::Scalar && depth % 4 == 0) {
                const bool vnni = kernel_ == W8A8Kernel::AvxVnni;
                if (packed && row_count == 1 && pitch == 64) {
                    if (vnni) w8a8::gemv64<true>(input, weights, y+j, *sx, sw, depth, g == 0);
                    else w8a8::gemv64<false>(input, weights, y+j, *sx, sw, depth, g == 0);
                    continue;
                }
#if defined(TINYINFER_HAS_AVX_VNNI)
                if (bulk && packed && pitch==64) {
                    for (std::size_t col : {0u,32u})
                        bulk(input,weights+col*depth,y+j+col,sx,sw+col,row_count,width_,n,groups,depth,g==0);
                    continue;
                }
#endif
                const auto kernel = packed ?
                    (vnni ? w8a8::panel32<true,true> : w8a8::panel32<false,true>) :
                    (vnni ? w8a8::panel32<true> : w8a8::panel32<false>);
                for (; c + 32 <= pitch; c += 32)
                    kernel(input, weights + (packed ? c*depth : c), y + j + c, sx, sw + c, row_count,
                           width_, n, pitch, groups, depth, g == 0);
            }
#endif
            if (packed) {
                for (; c + 32 <= pitch; c += 32) {
                    for (std::size_t r = 0; r < row_count; ++r) {
                        std::int32_t sums[32]{};
                        const auto* x = input + r*width_;
                        for (std::size_t t = 0; t < depth; ++t) {
                            const auto* w = weights + c*depth + (t/4)*128 + t%4;
                            for (std::size_t i = 0; i < 32; ++i) sums[i] += x[t]*w[4*i];
                        }
                        auto* dst = y + r*n + j + c;
                        for (std::size_t i = 0; i < 32; ++i)
                            dst[i] = (g ? dst[i] : 0.f) + float(sums[i]) * (sx[r*groups] * sw[c+i]);
                    }
                }
            }
            // A compact tail or a final group not divisible by four
            // uses the same bounded INT32 reduction as the scalar oracle.
            if (c == pitch) continue;
            for (std::size_t r = 0; r < row_count; ++r) {
                std::int32_t sums[64]{};
                const auto* x = input + r*width_;
                for (std::size_t t = 0; t < depth; ++t) {
                    const auto* w = packed ? weights + c*depth + t*(pitch-c) : weights + t*pitch + c;
                    for (auto i = c; i < pitch; ++i) sums[i] += x[t]*w[i-c];
                }
                auto* dst = y + r*n + j;
                for (auto i = c; i < pitch; ++i)
                    dst[i] = (g ? dst[i] : 0.f) + float(sums[i]) * (sx[r*groups] * sw[i]);
            }
        }
    }
}

void gemv_packed_simd(const Tensor& lhs, const PackedMatMulRhs& rhs, Tensor& output,
                      ThreadPool* pool) {
    validate_packed_matmul(lhs, rhs, output);
    if (lhs.shape()[0] != 1) throw std::invalid_argument("GEMV requires one input row");
    if (rhs.layout() == WeightLayout::Int8Panel64) return project_int8(lhs, rhs, output, pool);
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
                    for (; j < end; ++j) y[j] += scalar * w[j];
                }
            }
        });
        return;
    }
#endif
    matmul_packed_simd(lhs, rhs, output, {}, pool);
}

std::size_t matmul_simd_width() noexcept {
    return simd_width();
}

bool prefer_gemm_fusion(std::size_t rows, std::size_t inner,
                        std::size_t columns, const GemmEpilogue& epilogue) noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)
    const auto layout = epilogue.bias_layout();
    const bool measured_rows = rows == 16 ||
        ((rows == 1 || rows == 64) && layout == GemmBiasLayout::Row && epilogue.relu());
    const bool measured_activation = epilogue.relu() || layout == GemmBiasLayout::Row;
    return measured_rows && measured_activation && inner == 128 && columns == 128 &&
           layout != GemmBiasLayout::None && epilogue.supports_fusion();
#else
    (void)rows; (void)inner; (void)columns; (void)epilogue;
    return false;
#endif
}

}  // namespace tinyinfer::cpu
