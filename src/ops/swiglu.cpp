#include "tinyinfer/ops/swiglu.h"
#include "decoder_ops_internal.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tinyinfer::ops {

Tensor swiglu(const Tensor& gate, const Tensor& up) {
    Tensor output(gate.shape());
    swiglu_out(output, gate, up);
    return output;
}

template <bool Bulk>
static void apply_swiglu(Tensor& output, const Tensor& gate, const Tensor& up) {
    detail::check_operand(output, gate);
    detail::check_operand(output, up);
    auto* dst = output.data<float>();
    if (gate.is_contiguous() && up.is_contiguous()) {
        const auto* x = gate.data<float>();
        const auto* y = up.data<float>();
        const auto n = output.numel();
        std::size_t i = 0;
#if defined(__AVX2__)
        // Keep libm's expf rounding and the stable negative branch. Process
        // the remaining arithmetic in eight lanes, loading both inputs first.
        const auto zero = _mm256_setzero_ps();
        const auto one = _mm256_set1_ps(1.f);
        auto combine = [&](std::size_t i, __m256 e) {
            const auto g = _mm256_loadu_ps(x + i);
            const auto u = _mm256_loadu_ps(y + i);
            const auto neg = _mm256_cmp_ps(g, zero, _CMP_LT_OQ);
            // exp(-abs(x)) underflows to zero for large negative x.
            // Replace -inf before multiplication to avoid -inf * 0.
            const auto underflow = _mm256_and_ps(neg, _mm256_cmp_ps(e, zero, _CMP_EQ_OQ));
            const auto safe = _mm256_blendv_ps(g, _mm256_set1_ps(-0.f), underflow);
            const auto num = _mm256_mul_ps(safe, _mm256_blendv_ps(one, e, neg));
            const auto silu = _mm256_div_ps(num, _mm256_add_ps(one, e));
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(silu, u));
        };
        if constexpr (Bulk) {
            // Separate libm calls from the four independent SIMD divisions.
            // Bitwise sign insertion computes -abs(x), including signed zeros.
            alignas(32) float e[32];
            for (; i + 32 <= n; i += 32) {
                for (int j = 0; j < 32; j += 8)
                    _mm256_store_ps(e + j,
                                    _mm256_or_ps(_mm256_loadu_ps(x + i + j), _mm256_set1_ps(-0.f)));
                for (float& v : e)
                    v = std::exp(v);
                for (int j = 0; j < 32; j += 8)
                    combine(i + j, _mm256_load_ps(e + j));
            }
        }
        for (; i + 8 <= n; i += 8) {
            alignas(32) float exponents[8];
            for (int j = 0; j < 8; ++j)
                exponents[j] = std::exp(-std::abs(x[i + j]));
            combine(i, _mm256_load_ps(exponents));
        }
#endif
        for (; i < n; ++i)
            dst[i] = detail::silu_value(x[i]) * y[i];
        return;
    }
    for (std::size_t i = 0; i < output.numel(); ++i)
        dst[i] = detail::silu_value(detail::read(gate, i)) * detail::read(up, i);
}

void swiglu_out(Tensor& output, const Tensor& gate, const Tensor& up) {
    apply_swiglu<false>(output, gate, up);
}

void swiglu_batch_out(Tensor& gate, const Tensor& up) {
    apply_swiglu<true>(gate, gate, up);
}

} // namespace tinyinfer::ops
