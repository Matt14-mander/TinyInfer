#pragma once

#include <cstddef>

namespace tinyinfer::ops::detail {

// Keep ordinary and prepared width-4 reductions in the same compiled kernel.
// Unrolling just one variant can change FP32 rounding on native FMA builds.
void width4_layer_norm(const float* input, const float* scale, float* output,
                       std::size_t rows, float epsilon);

}  // namespace tinyinfer::ops::detail
