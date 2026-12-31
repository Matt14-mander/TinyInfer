#pragma once

#include "tinyinfer/core/tensor.h"

#include <cmath>
#include <stdexcept>

namespace tinyinfer::ops::detail {

inline void check_operand(const Tensor& out, const Tensor& x, bool scale = false) {
    if (x.dtype() != DataType::Float32 || out.dtype() != DataType::Float32 ||
        !out.is_contiguous() || (!scale && out.shape() != x.shape()))
        throw std::invalid_argument("expected FP32 operands and matching contiguous output");

    const auto& a = out.storage();
    const auto& b = x.storage();
    if (!out.numel() || a.buffer() != b.buffer())
        return;
    if (!scale && x.is_contiguous() && a.byte_offset() == b.byte_offset())
        return;
    if (a.byte_offset() < b.byte_offset() + b.size_bytes() &&
        b.byte_offset() < a.byte_offset() + a.size_bytes())
        throw std::invalid_argument("unsafe output overlap");
}

inline float read(const Tensor& x, std::size_t i) {
    return x.data<float>()[x.is_contiguous() ? i : x.layout().storage_offset(i)];
}

inline float silu_value(float x) {
    // Avoid exp overflow for large negative inputs.
    if (x >= 0)
        return x / (1.f + std::exp(-x));
    if (std::isinf(x))
        return -0.f;
    const float e = std::exp(x);
    return x * e / (1.f + e);
}

} // namespace tinyinfer::ops::detail
