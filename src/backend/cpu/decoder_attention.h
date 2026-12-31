#pragma once

#include "decoder_weights.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace tinyinfer::cpu {

namespace decode_detail {
template <class Normalize>
void attend_head(const DecoderWeights& w,
                 DecoderKvSegments spans,
                 std::int64_t visible,
                 std::int64_t query_head,
                 const float* head,
                 float* out,
                 float* logits,
                 Normalize normalize) {
    const auto d = w.head_width;
    const auto kv = (query_head / w.group_size) * d;
    std::int64_t pos = 0;
    for (std::size_t i = 0; pos < visible; ++i) {
        const auto& span = spans.data[i];
        const auto rows = std::min(span.rows, visible - pos);
        for (std::int64_t r = 0; r < rows; ++r) {
            const float* key = span.keys + r * w.kv_width + kv;
            float dot = 0.f;
            for (std::int64_t j = 0; j < d; ++j) {
#if defined(__FMA__) && defined(__GNUC__)
                // Native GCC contracts strided Dense QK into scalar FMAs.
                // A contiguous vectorized reduction otherwise rounds the
                // products separately before adding them in order.
                dot = std::fma(head[j], key[j], dot);
#else
                dot += head[j] * key[j];
#endif
            }
            logits[pos++] = dot * w.attention_scale;
        }
    }

    // One normalization over the causal history, never one per page.
    const float* weights = normalize();

    // Carry each FP32 accumulator across pages in logical token order.
    std::fill_n(out, d, 0.f);
    pos = 0;
    for (std::size_t i = 0; pos < visible; ++i) {
        const auto& span = spans.data[i];
        const auto rows = std::min(span.rows, visible - pos);
        for (std::int64_t r = 0; r < rows; ++r) {
            const float* value = span.values + r * w.kv_width + kv;
            const float p = weights[pos++];
            for (std::int64_t j = 0; j < d; ++j)
                out[j] += p * value[j];
        }
    }
}

// One contiguous row, with the same reduction order as softmax_out.
inline void normalize_scores(float* row, std::int64_t n) {
    float maximum = row[0];
    for (std::int64_t i = 1; i < n; ++i)
        maximum = std::max(maximum, row[i]);
    float denominator = 0.f;
    for (std::int64_t i = 0; i < n; ++i) {
        row[i] = std::exp(row[i] - maximum);
        denominator += row[i];
    }
    for (std::int64_t i = 0; i < n; ++i)
        row[i] /= denominator;
}
} // namespace decode_detail

} // namespace tinyinfer::cpu
