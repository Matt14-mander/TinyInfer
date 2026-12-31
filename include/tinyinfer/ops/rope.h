#pragma once

#include "tinyinfer/core/tensor.h"

namespace tinyinfer::ops {

// Llama split-half rotation of one FP32 Q or K projection [tokens, heads * D].
// D must be positive and even. Row t uses logical position start_position + t.
// Pass Q and K separately with their respective head counts. Leave V unchanged.
Tensor rope(const Tensor& input,
            std::int64_t heads,
            std::int64_t start_position = 0,
            float theta = 10000.f);

// Strided input is supported. Reuse a matching contiguous FP32 output or
// rotate a contiguous input in place. Partial overlap is rejected.
void rope_out(Tensor& output,
              const Tensor& input,
              std::int64_t heads,
              std::int64_t start_position = 0,
              float theta = 10000.f);

} // namespace tinyinfer::ops
