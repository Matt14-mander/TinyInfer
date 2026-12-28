#pragma once

#include "tinyinfer/core/tensor.h"

namespace tinyinfer::ops {

// Elementwise SiLU(gate) * up on equal shapes. Projections are external.
// FP32 inputs may be strided. Output must be contiguous and match the input
// shape. Exact in-place updates are allowed, partial overlap is rejected.
Tensor swiglu(const Tensor& gate, const Tensor& up);
void swiglu_out(Tensor& output, const Tensor& gate, const Tensor& up);

// In-place Gate = SiLU(Gate) * Up, optimized for contiguous bulk stripes.
void swiglu_batch_out(Tensor& gate, const Tensor& up);

}  // namespace tinyinfer::ops
