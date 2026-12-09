#include "tinyinfer/ops/swiglu.h"
#include "decoder_ops_internal.h"

namespace tinyinfer::ops {

Tensor swiglu(const Tensor& gate, const Tensor& up) {
    Tensor output(gate.shape());
    swiglu_out(output, gate, up);
    return output;
}

void swiglu_out(Tensor& output, const Tensor& gate, const Tensor& up) {
    detail::check_operand(output, gate);
    detail::check_operand(output, up);
    auto* dst = output.data<float>();
    for (std::size_t i = 0; i < output.numel(); ++i)
        dst[i] = detail::silu_value(detail::read(gate, i)) * detail::read(up, i);
}

}  // namespace tinyinfer::ops
