#pragma once

#include "tinyinfer/core/tensor.h"

namespace tinyinfer::ops {

// Normalize the last nonempty dimension H with scale [H] and finite positive epsilon.
// FP32 inputs may be strided. Output must be contiguous and match the input
// shape. Exact in-place updates are allowed for input only, partial overlap is rejected.
Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon = 1e-5F);
void rms_norm_out(Tensor& output, const Tensor& input, const Tensor& weight, float epsilon = 1e-5F);

// Write residual = input + update and normalized = RMSNorm(residual).
// Contiguous FP32 operands only. The two outputs must be disjoint. Exact
// in-place input or update is supported, partial overlaps are rejected.
void add_rms_norm_out(Tensor& residual,
                      Tensor& normalized,
                      const Tensor& input,
                      const Tensor& update,
                      const Tensor& weight,
                      float epsilon = 1e-5F);

} // namespace tinyinfer::ops
