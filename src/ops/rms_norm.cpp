#include "tinyinfer/ops/rms_norm.h"
#include "decoder_ops_internal.h"

namespace tinyinfer::ops {

Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon) {
    Tensor output(input.shape());
    rms_norm_out(output, input, weight, epsilon);
    return output;
}

void rms_norm_out(Tensor& output, const Tensor& input, const Tensor& weight, float epsilon) {
    if (!input.rank() || input.shape().back() <= 0 || weight.rank() != 1 ||
        weight.shape()[0] != input.shape().back())
        throw std::invalid_argument("rms_norm requires input [..., H] and weight [H], H > 0");
    if (!std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("rms_norm epsilon must be finite and positive");
    detail::check_operand(output, input);
    detail::check_operand(output, weight, true);

    const auto width = static_cast<std::size_t>(input.shape().back());
    auto* dst = output.data<float>();
    for (std::size_t base = 0; base < input.numel(); base += width) {
        // Accumulate before writing so the input row can also be the destination.
        double sum = 0;
        for (std::size_t j = 0; j < width; ++j) {
            const double x = detail::read(input, base + j);
            sum += x * x;
        }
        const double inv = 1.0 / std::sqrt(sum / width + epsilon);
        for (std::size_t j = 0; j < width; ++j)
            dst[base + j] = static_cast<float>(detail::read(input, base + j) * inv *
                                               detail::read(weight, j));
    }
}

}  // namespace tinyinfer::ops
