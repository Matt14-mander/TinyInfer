#pragma once

#include "tinyinfer/core/tensor.h"

namespace tinyinfer::ops {

// SiLU(x) = x * sigmoid(x).
// FP32 inputs may be strided. Output must be contiguous and match the input
// shape. Exact in-place updates are allowed, partial overlap is rejected.
Tensor silu(const Tensor& input);
void silu_out(Tensor& output, const Tensor& input);

}  // namespace tinyinfer::ops
