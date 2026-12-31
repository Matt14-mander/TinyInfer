#include "tinyinfer/ops/rope.h"
#include "decoder_ops_internal.h"

#include <limits>

namespace tinyinfer::ops {

Tensor rope(const Tensor& input, std::int64_t heads, std::int64_t start_position, float theta) {
    Tensor output(input.shape());
    rope_out(output, input, heads, start_position, theta);
    return output;
}

void rope_out(Tensor& output,
              const Tensor& input,
              std::int64_t heads,
              std::int64_t start_position,
              float theta) {
    detail::check_operand(output, input);
    if (input.rank() != 2 || heads <= 0 || input.shape()[1] <= 0 || input.shape()[1] % heads ||
        (input.shape()[1] / heads) % 2)
        throw std::invalid_argument("rope expects [tokens, heads * D] with positive even D");
    const auto rows = input.shape()[0];
    if (start_position < 0 ||
        (rows && start_position > std::numeric_limits<std::int64_t>::max() - (rows - 1)))
        throw std::invalid_argument("invalid rope position range");
    if (!std::isfinite(theta) || theta <= 1.f)
        throw std::invalid_argument("rope theta must be finite and greater than one");
    if (!rows)
        return;

    const auto width = static_cast<std::size_t>(input.shape()[1]);
    const auto dim = width / static_cast<std::size_t>(heads);
    const auto half = dim / 2;
    auto* dst = output.data<float>();
    // Share the frequency across rows and each sin/cos pair across heads.
    for (std::size_t d = 0; d < half; ++d) {
        const float divisor = std::pow(theta, static_cast<float>(d) / static_cast<float>(half));
        for (std::int64_t row = 0; row < rows; ++row) {
            const float angle = static_cast<float>(start_position + row) / divisor;
            const float c = std::cos(angle), s = std::sin(angle);
            const auto base = static_cast<std::size_t>(row) * width;
            for (std::size_t offset = 0; offset < width; offset += dim) {
                const auto i = base + offset + d;
                const auto j = i + half;
                const float a = detail::read(input, i), b = detail::read(input, j);
                dst[i] = a * c - b * s;
                dst[j] = b * c + a * s;
            }
        }
    }
}

} // namespace tinyinfer::ops
