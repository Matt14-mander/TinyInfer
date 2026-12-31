#pragma once

#include "tinyinfer/core/tensor.h"
#include <array>

namespace tinyinfer::ops {

struct Conv2DOptions {
    std::array<std::int64_t, 2> strides{1, 1};
    std::array<std::int64_t, 2> dilations{1, 1};
    std::array<std::int64_t, 4> pads{0, 0, 0, 0}; // top, left, bottom, right
};

// FP32 NCHW x OIHW cross-correlation with zero padding and optional [O] bias.
// All dimensions are positive. Inputs may be strided views.
Tensor conv2d(const Tensor& input,
              const Tensor& weight,
              const Tensor* bias = nullptr,
              const Conv2DOptions& options = {});

// Output must be contiguous FP32 with the inferred shape. Its storage range
// must be disjoint from the storage ranges of all operands.
void conv2d_out(Tensor& output,
                const Tensor& input,
                const Tensor& weight,
                const Tensor* bias = nullptr,
                const Conv2DOptions& options = {});

} // namespace tinyinfer::ops
