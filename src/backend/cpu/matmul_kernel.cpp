#include "tinyinfer/backend/cpu/matmul_kernel.h"

#include "matmul_internal.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace tinyinfer::cpu {
using matmul_detail::project_int8;
using matmul_detail::split_columns;
using matmul_detail::validate_packed_matmul;

namespace {

void validate_matmul(const Tensor& lhs, const Tensor& rhs, const Tensor& output) {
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
    if (output.shape()[0] != lhs.shape()[0] || output.shape()[1] != rhs.shape()[1]) {
        throw std::invalid_argument("CPU MatMul output shape is incorrect");
    }
    if (!output.is_contiguous()) {
        throw std::invalid_argument("CPU MatMul output must be contiguous");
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
void accumulate_simd_dot(float* output,
                         const float* lhs_row,
                         std::size_t lhs_inner_stride,
                         const float* packed_rhs,
                         std::size_t columns,
                         std::size_t column,
                         std::size_t inner_begin,
                         std::size_t inner_end,
                         const GemmEpilogue* epilogue,
                         std::size_t row,
                         bool final_block) {
#if defined(__AVX2__)
    auto accumulator = _mm256_loadu_ps(output + column);
    for (auto k = inner_begin; k < inner_end; ++k) {
        const auto lhs_vector = _mm256_set1_ps(lhs_row[k * lhs_inner_stride]);
        const auto rhs_vector = _mm256_loadu_ps(packed_rhs + k * columns + column);
#if defined(__FMA__)
        accumulator = _mm256_fmadd_ps(lhs_vector, rhs_vector, accumulator);
#else
        accumulator = _mm256_add_ps(accumulator, _mm256_mul_ps(lhs_vector, rhs_vector));
#endif
    }
    if constexpr (Fused) {
        if (final_block) {
            if (epilogue->alpha() != 1.0F || epilogue->relu())
                accumulator = _mm256_mul_ps(accumulator, _mm256_set1_ps(epilogue->alpha()));
            if (epilogue->bias_layout() != GemmBiasLayout::None) {
                const auto* bias = epilogue->bias_data() + row * epilogue->row_stride();
                const auto values = epilogue->column_stride() == 0 ? _mm256_set1_ps(*bias)
                                                                   : _mm256_loadu_ps(bias + column);
                accumulator = _mm256_add_ps(accumulator, values);
            }
            // std::max(0, x) returns +0 for NaN and both signed zeros.
            if (epilogue->relu())
                accumulator = _mm256_and_ps(
                    _mm256_cmp_ps(accumulator, _mm256_set1_ps(0.0F), _CMP_GT_OQ), accumulator);
        }
    }
    _mm256_storeu_ps(output + column, accumulator);
#elif defined(__SSE2__)
    auto accumulator = _mm_loadu_ps(output + column);
    for (auto k = inner_begin; k < inner_end; ++k) {
        const auto lhs_vector = _mm_set1_ps(lhs_row[k * lhs_inner_stride]);
        const auto rhs_vector = _mm_loadu_ps(packed_rhs + k * columns + column);
        accumulator = _mm_add_ps(accumulator, _mm_mul_ps(lhs_vector, rhs_vector));
    }
    if constexpr (Fused) {
        if (final_block) {
            if (epilogue->alpha() != 1.0F || epilogue->relu())
                accumulator = _mm_mul_ps(accumulator, _mm_set1_ps(epilogue->alpha()));
            if (epilogue->bias_layout() != GemmBiasLayout::None) {
                const auto* bias = epilogue->bias_data() + row * epilogue->row_stride();
                const auto values = epilogue->column_stride() == 0 ? _mm_set1_ps(*bias)
                                                                   : _mm_loadu_ps(bias + column);
                accumulator = _mm_add_ps(accumulator, values);
            }
            // std::max(0, x) returns +0 for NaN and both signed zeros.
            if (epilogue->relu())
                accumulator = _mm_and_ps(_mm_cmpgt_ps(accumulator, _mm_set1_ps(0.0F)), accumulator);
        }
    }
    _mm_storeu_ps(output + column, accumulator);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    auto accumulator = vld1q_f32(output + column);
    for (auto k = inner_begin; k < inner_end; ++k) {
        const auto lhs_vector = vdupq_n_f32(lhs_row[k * lhs_inner_stride]);
        const auto rhs_vector = vld1q_f32(packed_rhs + k * columns + column);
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
                const auto values =
                    epilogue->column_stride() == 0 ? vdupq_n_f32(*bias) : vld1q_f32(bias + column);
                accumulator = vaddq_f32(accumulator, values);
            }
            if (epilogue->relu())
                accumulator = vreinterpretq_f32_u32(vandq_u32(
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

} // namespace

PackedMatMulRhs::PackedMatMulRhs(const Tensor& rhs) : PackedMatMulRhs(rhs, false) {}

PackedMatMulRhs::PackedMatMulRhs(const Tensor& rhs,
                                 bool transpose,
                                 WeightLayout layout,
                                 std::size_t group_size) {
    if (rhs.dtype() != DataType::Float32 || rhs.rank() != 2) {
        throw std::invalid_argument("PackedMatMulRhs expects a rank-2 float32 tensor");
    }
    inner_ = static_cast<std::size_t>(rhs.shape()[transpose ? 1 : 0]);
    columns_ = static_cast<std::size_t>(rhs.shape()[transpose ? 0 : 1]);
    const auto* source = rhs.data<float>();
    const auto inner_stride = static_cast<std::size_t>(rhs.strides()[transpose ? 1 : 0]);
    const auto column_stride = static_cast<std::size_t>(rhs.strides()[transpose ? 0 : 1]);
    const bool int4 = layout == WeightLayout::Int4K4;
    if (int4 || layout == WeightLayout::Int8Panel64) {
        if (int4 && (!inner_ || !columns_ || inner_ % 4 || columns_ % 64))
            throw std::invalid_argument(
                "Int4K4 requires nonempty K multiple of 4, N multiple of 64");
        const float bound = int4 ? 7.f : 127.f;
        if (group_size != 32 && group_size != 64 && group_size != 128)
            throw std::invalid_argument("quantization group size must be 32, 64 or 128");
        group_size_ = group_size;
        layout_ = layout;
        if (!inner_ || !columns_)
            return;
        if (int4) {
            nibbles_.resize(inner_ * columns_ / 2);
            preinterleaved_ = true;
        } else
            quantized_.resize(inner_ * columns_);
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
                        if (!std::isfinite(value))
                            throw std::invalid_argument("non-finite quantized weight");
                        scale[c] = std::max(scale[c], std::abs(value));
                    }
                }
                for (std::size_t c = 0; c < width; ++c)
                    scale[c] = scale[c] == 0 ? 1.f
                                             : std::max(scale[c] / bound,
                                                        std::numeric_limits<float>::denorm_min());
                for (std::size_t r = 0; r < depth; ++r) {
                    for (std::size_t c = 0; c < width; ++c) {
                        const auto q =
                            std::round(src[r * inner_stride + c * column_stride] / scale[c]);
                        const auto code = static_cast<std::int8_t>(std::clamp(q, -bound, bound));
                        if (int4) {
                            // [K/4,32,4], pairing c and c+32 for one vector load.
                            const auto index = offset / 2 + (r / 4) * 128 + (c % 32) * 4 + r % 4;
                            nibbles_[index] |=
                                static_cast<std::uint8_t>((code + 8) << (c < 32 ? 0 : 4));
                        } else
                            quantized_[offset + r * width + c] = code;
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
                if (column_stride == 1)
                    std::copy_n(src, 64, dst);
                else
                    for (std::size_t i = 0; i < 64; ++i)
                        dst[i] = src[i * column_stride];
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
                sum += lhs.at({static_cast<std::int64_t>(row), static_cast<std::int64_t>(k)}) *
                       rhs.at({static_cast<std::int64_t>(k), static_cast<std::int64_t>(column)});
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
                       rhs_data[k * rhs_inner_stride + column * rhs_column_stride];
            }
            output_data[row * columns + column] = sum;
        }
    }
}

void matmul_blocked(const Tensor& lhs,
                    const Tensor& rhs,
                    Tensor& output,
                    MatMulBlockSize block_size) {
    validate_matmul(lhs, rhs, output);
    if (block_size.rows == 0 || block_size.columns == 0 || block_size.inner == 0) {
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

    for (std::size_t row_block = 0; row_block < rows; row_block += block_size.rows) {
        const auto row_end = std::min(row_block + block_size.rows, rows);
        for (std::size_t column_block = 0; column_block < columns;
             column_block += block_size.columns) {
            const auto column_end = std::min(column_block + block_size.columns, columns);
            for (std::size_t inner_block = 0; inner_block < inner;
                 inner_block += block_size.inner) {
                const auto inner_end = std::min(inner_block + block_size.inner, inner);
                for (std::size_t row = row_block; row < row_end; ++row) {
                    for (std::size_t k = inner_block; k < inner_end; ++k) {
                        const auto lhs_value =
                            lhs_data[row * lhs_row_stride + k * lhs_inner_stride];
                        for (std::size_t column = column_block; column < column_end; ++column) {
                            output_data[row * columns + column] +=
                                lhs_value *
                                rhs_data[k * rhs_inner_stride + column * rhs_column_stride];
                        }
                    }
                }
            }
        }
    }
}

std::size_t projection_threads(const ThreadPool& pool,
                               std::size_t rows,
                               std::size_t weight_bytes,
                               std::size_t column_tiles) noexcept {
    constexpr std::size_t grain = 512 * 1024;
    if (!rows || column_tiles < 2)
        return 1;
    const auto available = std::min(pool.size(), column_tiles);
    // Long prompts reuse each weight many times. Even a narrow KV
    // projection can amortize a dispatch at this point.
    if (pool.policy() == ThreadPolicy::Hybrid && rows >= 16 && weight_bytes >= grain / 2)
        return std::min({available, std::size_t{16}, weight_bytes / (grain / 8)});
    if (weight_bytes < grain)
        return 1;
    if (pool.policy() == ThreadPolicy::Fixed)
        return available;

    // P9.5: large vocabulary GEMV saturates later than decode FFN.
    // Work per weight increases with prompt rows. Cap the multiplier
    // before computing the grain to keep the arithmetic bounded.
    const std::size_t limit =
        rows == 1 ? (weight_bytes >= 32 * 1024 * 1024 ? 12 : 4) : (rows <= 4 ? 4 : 16);
    const auto bytes_per_thread = grain / std::min<std::size_t>(rows, 8);
    return std::min({available, limit, weight_bytes / bytes_per_thread});
}

namespace {
template <bool Fused>
void run_packed(const Tensor& lhs,
                const PackedMatMulRhs& rhs,
                Tensor& output,
                MatMulBlockSize block_size,
                const GemmEpilogue* epilogue,
                ThreadPool* pool = nullptr) {
    validate_packed_matmul(lhs, rhs, output);
    if (block_size.rows == 0 || block_size.columns == 0 || block_size.inner == 0) {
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
        if constexpr (Fused)
            apply_gemm_epilogue(output, *epilogue);
        return;
    }
    const auto pitch = rhs.row_stride();
    auto* output_data = output.data<float>();
    if (output.numel() > 0) {
        std::fill(output_data, output_data + output.numel(), 0.0F);
    }
    // Avoid forming row pointers from null storage for a zero-K product.
    if (rows == 0 || inner == 0 || columns == 0) {
        if constexpr (Fused)
            apply_gemm_epilogue(output, *epilogue);
        return;
    }

    split_columns(pool, rows, rhs, block_size.columns, [&](std::size_t first, std::size_t last) {
        for (std::size_t row_block = 0; row_block < rows; row_block += block_size.rows) {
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
                    const auto inner_end = std::min(inner_block + block_size.inner, inner);
                    for (std::size_t row = row_block; row < row_end; ++row) {
                        const auto* lhs_row = lhs_data + row * lhs_row_stride;
                        auto* output_row = output_data + row * columns;
                        auto column = column_block;
                        const auto width = simd_width();
                        if (width > 1) {
                            for (; column + width <= column_end; column += width) {
                                accumulate_simd_dot<Fused>(output_row,
                                                           lhs_row,
                                                           lhs_inner_stride,
                                                           rhs_data,
                                                           pitch,
                                                           column,
                                                           inner_block,
                                                           inner_end,
                                                           epilogue,
                                                           row,
                                                           inner_end == inner);
                            }
                        }
                        for (; column < column_end; ++column) {
                            auto sum = output_row[column];
                            for (std::size_t k = inner_block; k < inner_end; ++k) {
                                sum += lhs_row[k * lhs_inner_stride] * rhs_data[k * pitch + column];
                            }
                            if constexpr (Fused) {
                                if (inner_end == inner)
                                    sum = epilogue->finish(sum, row, column);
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

void matmul_packed_simd(const Tensor& lhs,
                        const PackedMatMulRhs& rhs,
                        Tensor& output,
                        MatMulBlockSize block_size,
                        ThreadPool* pool) {
    run_packed<false>(lhs, rhs, output, block_size, nullptr, pool);
}

void matmul_packed_gemm(const Tensor& lhs,
                        const PackedMatMulRhs& rhs,
                        Tensor& output,
                        const GemmEpilogue& epilogue,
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

std::size_t matmul_simd_width() noexcept {
    return simd_width();
}

bool prefer_gemm_fusion(std::size_t rows,
                        std::size_t inner,
                        std::size_t columns,
                        const GemmEpilogue& epilogue) noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)
    const auto layout = epilogue.bias_layout();
    const bool measured_rows = rows == 16 || ((rows == 1 || rows == 64) &&
                                              layout == GemmBiasLayout::Row && epilogue.relu());
    const bool measured_activation = epilogue.relu() || layout == GemmBiasLayout::Row;
    return measured_rows && measured_activation && inner == 128 && columns == 128 &&
           layout != GemmBiasLayout::None && epilogue.supports_fusion();
#else
    (void)rows;
    (void)inner;
    (void)columns;
    (void)epilogue;
    return false;
#endif
}

} // namespace tinyinfer::cpu
