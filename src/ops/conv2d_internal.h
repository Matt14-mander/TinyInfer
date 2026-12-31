#pragma once

#include "tinyinfer/graph/node.h"
#include "tinyinfer/ops/conv2d.h"

namespace tinyinfer::ops::detail {

Conv2DOptions conv2d_options(const NodeAttributes& attributes, const Shape& weight);
Shape conv2d_shape(const Shape& input,
                   const Shape& weight,
                   const Shape* bias,
                   const Conv2DOptions& options);

} // namespace tinyinfer::ops::detail
