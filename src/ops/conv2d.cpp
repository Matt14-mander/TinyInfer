#include "ops/conv2d_internal.h"

#include <algorithm>

#include <limits>
#include <stdexcept>

namespace tinyinfer::ops {
namespace {

using Index = std::int64_t;

Index output_extent(
    Index input, Index kernel, Index stride, Index dilation, Index before, Index after) {
    if (stride <= 0 || dilation <= 0 || before < 0 || after < 0)
        throw std::invalid_argument("Conv2D needs positive strides/dilations and nonnegative pads");

    constexpr Index limit = std::numeric_limits<Index>::max();
    if (before > limit - input || after > limit - input - before ||
        kernel - 1 > (limit - 1) / dilation)
        throw std::overflow_error("Conv2D spatial extent overflow");

    const Index padded = input + before + after;
    const Index effective = 1 + (kernel - 1) * dilation;
    if (padded < effective)
        throw std::invalid_argument("Conv2D effective kernel exceeds padded input");
    return 1 + (padded - effective) / stride;
}

Shape output_shape(const Tensor& input,
                   const Tensor& weight,
                   const Tensor* bias,
                   const Conv2DOptions& options) {
    if (input.dtype() != DataType::Float32 || weight.dtype() != DataType::Float32 ||
        (bias && bias->dtype() != DataType::Float32))
        throw std::invalid_argument("Conv2D requires FP32 operands");

    return detail::conv2d_shape(
        input.shape(), weight.shape(), bias ? &bias->shape() : nullptr, options);
}

bool overlaps(const Storage& a, const Storage& b) {
    return a.buffer() == b.buffer() && a.byte_offset() < b.byte_offset() + b.size_bytes() &&
           b.byte_offset() < a.byte_offset() + a.size_bytes();
}

void correlate(Tensor& output,
               const Tensor& input,
               const Tensor& weight,
               const Tensor* bias,
               const Conv2DOptions& opts) {
    const auto& x = input.shape();
    const auto& w = weight.shape();
    const auto& xs = input.strides();
    const auto& ws = weight.strides();
    const float* inputs = input.data<float>();
    const float* weights = weight.data<float>();
    float* dest = output.data<float>();
    for (Index n = 0; n < x[0]; ++n) {
        for (Index o = 0; o < w[0]; ++o) {
            const float initial = bias ? bias->data<float>()[o * bias->strides()[0]] : 0.0F;
            for (Index row = 0; row < output.shape()[2]; ++row) {
                const Index top = row * opts.strides[0] - opts.pads[0];
                for (Index col = 0; col < output.shape()[3]; ++col) {
                    const Index left = col * opts.strides[1] - opts.pads[1];
                    float value = initial;
                    for (Index c = 0; c < x[1]; ++c) {
                        for (Index ky = 0; ky < w[2]; ++ky) {
                            const Index y = top + ky * opts.dilations[0];
                            if (y < 0 || y >= x[2])
                                continue;
                            for (Index kx = 0; kx < w[3]; ++kx) {
                                const Index xx = left + kx * opts.dilations[1];
                                if (xx < 0 || xx >= x[3])
                                    continue;
                                value += inputs[n * xs[0] + c * xs[1] + y * xs[2] + xx * xs[3]] *
                                         weights[o * ws[0] + c * ws[1] + ky * ws[2] + kx * ws[3]];
                            }
                        }
                    }
                    *dest++ = value;
                }
            }
        }
    }
}

} // namespace

namespace detail {

Conv2DOptions conv2d_options(const NodeAttributes& attributes, const Shape& weight) {
    Conv2DOptions opts;
    const auto read_list = [&](const char* key, auto& dest) {
        const auto found = attributes.find(key);
        if (found == attributes.end())
            return;
        const auto& list = std::get<std::vector<std::int64_t>>(found->second);
        if (list.size() != dest.size())
            throw std::invalid_argument(std::string("Conv invalid length for ") + key);
        std::copy(list.begin(), list.end(), dest.begin());
    };
    read_list("pads", opts.pads);
    read_list("strides", opts.strides);
    read_list("dilations", opts.dilations);
    const auto group = attributes.find("group");
    if (group != attributes.end() && std::get<std::int64_t>(group->second) != 1)
        throw std::invalid_argument("Conv requires group=1");
    const auto pad = attributes.find("auto_pad");
    if (pad != attributes.end() && std::get<std::string>(pad->second) != "NOTSET")
        throw std::invalid_argument("Conv requires explicit pads");
    const auto kernel = attributes.find("kernel_shape");
    if (kernel != attributes.end() &&
        (weight.size() != 4 || std::get<Shape>(kernel->second) != Shape{weight[2], weight[3]}))
        throw std::invalid_argument("Conv kernel_shape must match the weight");
    return opts;
}

Shape conv2d_shape(const Shape& x,
                   const Shape& w,
                   const Shape* bias,
                   const Conv2DOptions& options) {
    if (x.size() != 4 || w.size() != 4 || *std::min_element(x.begin(), x.end()) <= 0 ||
        *std::min_element(w.begin(), w.end()) <= 0)
        throw std::invalid_argument("Conv2D expects positive NCHW input and OIHW weights");
    if (x[1] != w[1] || (bias && *bias != Shape{w[0]}))
        throw std::invalid_argument("Conv2D input channels or bias shape mismatch");

    return {
        x[0],
        w[0],
        output_extent(
            x[2], w[2], options.strides[0], options.dilations[0], options.pads[0], options.pads[2]),
        output_extent(x[3],
                      w[3],
                      options.strides[1],
                      options.dilations[1],
                      options.pads[1],
                      options.pads[3])};
}

} // namespace detail

Tensor conv2d(const Tensor& input,
              const Tensor& weight,
              const Tensor* bias,
              const Conv2DOptions& options) {
    Tensor output(output_shape(input, weight, bias, options));
    correlate(output, input, weight, bias, options);
    return output;
}

void conv2d_out(Tensor& output,
                const Tensor& input,
                const Tensor& weight,
                const Tensor* bias,
                const Conv2DOptions& options) {
    const Shape shape = output_shape(input, weight, bias, options);
    if (output.shape() != shape || output.dtype() != DataType::Float32 || !output.is_contiguous())
        throw std::invalid_argument("Conv2D output must be contiguous FP32 with inferred shape");
    if (overlaps(output.storage(), input.storage()) ||
        overlaps(output.storage(), weight.storage()) ||
        (bias && overlaps(output.storage(), bias->storage())))
        throw std::invalid_argument("Conv2D output overlaps an operand");
    correlate(output, input, weight, bias, options);
}

} // namespace tinyinfer::ops
