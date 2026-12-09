#include "tinyinfer/ops/silu.h"
#include "decoder_ops_internal.h"

namespace tinyinfer::ops {

Tensor silu(const Tensor& input) {
    Tensor output(input.shape());
    silu_out(output, input);
    return output;
}

void silu_out(Tensor& output, const Tensor& input) {
    detail::check_operand(output, input);
    auto* dst = output.data<float>();
    for (std::size_t i = 0; i < output.numel(); ++i)
        dst[i] = detail::silu_value(detail::read(input, i));
}

}  // namespace tinyinfer::ops
