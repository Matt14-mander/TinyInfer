#include "tinyinfer/ops/rms_norm.h"
#include "decoder_ops_internal.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tinyinfer::ops {

Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon) {
    Tensor output(input.shape());
    rms_norm_out(output, input, weight, epsilon);
    return output;
}

namespace {
void validate(const Tensor& output, const Tensor& input, const Tensor& weight, float epsilon) {
    if (!input.rank() || input.shape().back() <= 0 || weight.rank() != 1 ||
        weight.shape()[0] != input.shape().back())
        throw std::invalid_argument("rms_norm requires input [..., H] and weight [H], H > 0");
    if (!std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("rms_norm epsilon must be finite and positive");
    detail::check_operand(output, input);
    detail::check_operand(output, weight, true);
}

template <bool Add>
void normalize_rows(float* dst,
                    const float* x,
                    const float* scale,
                    std::size_t n,
                    std::size_t width,
                    float epsilon,
                    float* residual,
                    const float* update) {
    for (std::size_t base = 0; base < n; base += width) {
        // FP32 residual and ordered FP64 reduction match separate add + RMSNorm.
        // Reassociating the sum into SIMD lanes would change the last bits.
        double sum = 0;
        for (std::size_t j = 0; j < width; ++j) {
            float v = x[base + j];
            if constexpr (Add) {
                v += update[base + j];
                residual[base + j] = v;
            }
            sum += static_cast<double>(v) * v;
        }
        const double inv = 1.0 / std::sqrt(sum / width + epsilon);
        const float* row = (Add ? residual : x) + base;
        std::size_t j = 0;
#if defined(__AVX2__)
        const auto factor = _mm256_set1_pd(inv);
        for (; j + 4 <= width; j += 4) {
            const auto v = _mm256_cvtps_pd(_mm_loadu_ps(row + j));
            const auto w = _mm256_cvtps_pd(_mm_loadu_ps(scale + j));
            const auto value = _mm256_mul_pd(_mm256_mul_pd(v, factor), w);
            _mm_storeu_ps(dst + base + j, _mm256_cvtpd_ps(value));
        }
#endif
        for (; j < width; ++j)
            dst[base + j] = static_cast<float>(row[j] * inv * scale[j]);
    }
}
} // namespace

void add_rms_norm_out(Tensor& residual,
                      Tensor& normalized,
                      const Tensor& input,
                      const Tensor& update,
                      const Tensor& weight,
                      float epsilon) {
    validate(normalized, input, weight, epsilon);
    detail::check_operand(normalized, update);
    detail::check_operand(residual, input);
    detail::check_operand(residual, update);
    detail::check_operand(residual, weight, true);
    detail::check_operand(normalized, residual, true);
    if (!input.is_contiguous() || !update.is_contiguous() || !weight.is_contiguous())
        throw std::invalid_argument("add_rms_norm requires contiguous inputs");
    normalize_rows<true>(normalized.data_f32(),
                         input.data_f32(),
                         weight.data_f32(),
                         input.numel(),
                         input.shape().back(),
                         epsilon,
                         residual.data_f32(),
                         update.data_f32());
}

void rms_norm_out(Tensor& output, const Tensor& input, const Tensor& weight, float epsilon) {
    validate(output, input, weight, epsilon);
    if (input.is_contiguous() && weight.is_contiguous()) {
        normalize_rows<false>(output.data_f32(),
                              input.data_f32(),
                              weight.data_f32(),
                              input.numel(),
                              input.shape().back(),
                              epsilon,
                              nullptr,
                              nullptr);
        return;
    }

    const auto width = static_cast<std::size_t>(input.shape().back());
    auto* dst = output.data<float>();
    for (std::size_t base = 0; base < input.numel(); base += width) {
        // Accumulate before writing so the input row can also be the destination.
        double sum = 0;
        for (std::size_t j = 0; j < width; ++j) {
            const double x = detail::read(input, base + j);
            sum += x * x;
        }
        const double inv = 1.0 / std::sqrt(sum / width + epsilon);
        for (std::size_t j = 0; j < width; ++j)
            dst[base + j] =
                static_cast<float>(detail::read(input, base + j) * inv * detail::read(weight, j));
    }
}

} // namespace tinyinfer::ops
