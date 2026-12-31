#include "tinyinfer/tinyinfer.h"

#include <cassert>
#include <limits>
#include <stdexcept>

using namespace tinyinfer;
using namespace tinyinfer::ops;

namespace {

template <class Error = std::invalid_argument, class F> void rejects(F f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected Conv2D validation failure");
}

void hand_calculated() {
    const auto input = Tensor::from_vector({1, 1, 2, 3}, {1, 2, 3, 4, 5, 6});
    const auto kernel = Tensor::from_vector({1, 1, 2, 2}, {1, 2, 3, 4});
    auto result = conv2d(input, kernel);
    assert((result.shape() == Shape{1, 1, 1, 2}));
    assert(result.at(0) == 37 && result.at(1) == 47);

    Conv2DOptions opts;
    opts.pads = {1, 0, 0, 2};
    opts.strides = {1, 2};
    opts.dilations = {1, 2};
    result = conv2d(input, kernel, nullptr, opts);
    assert((result.shape() == Shape{1, 1, 2, 2}));
    const float expected[] = {15, 9, 43, 21};
    for (size_t i = 0; i < 4; ++i)
        assert(result.at(i) == expected[i]);
}

void strided_operands() {
    Tensor input_storage({2, 2, 4, 7}), weight_storage({3, 2, 2, 5});
    const auto bias = Tensor::from_vector({6}, {0, 1, 0, -2, 0, 3}).slice(0, 1, 6, 2);
    for (size_t i = 0; i < input_storage.numel(); ++i)
        input_storage.at(i) = static_cast<int>(i % 13) - 6;
    for (size_t i = 0; i < weight_storage.numel(); ++i)
        weight_storage.at(i) = static_cast<int>(i % 7) - 3;
    const auto input = input_storage.slice(3, 1, 7, 2);
    const auto weight = weight_storage.slice(3, 0, 5, 2);
    Tensor output({2, 3, 3, 1});
    conv2d_out(output, input, weight, &bias);
    for (int n = 0; n < 2; ++n)
        for (int o = 0; o < 3; ++o)
            for (int row = 0; row < 3; ++row) {
                float expected = bias.at({o});
                for (int c = 0; c < 2; ++c)
                    for (int h = 0; h < 2; ++h)
                        for (int w = 0; w < 3; ++w)
                            expected += input_storage.at({n, c, row + h, 1 + 2 * w}) *
                                        weight_storage.at({o, c, h, 2 * w});
                assert(output.at({n, o, row, 0}) == expected);
            }
}

void validation() {
    const auto x = Tensor::from_vector({1, 1, 1, 2}, {5, 6});
    const auto w = Tensor::from_vector({1, 1, 1, 1}, {2});
    auto out = Tensor::from_vector(x.shape(), {-9, -9});
    rejects([&] { conv2d_out(out, x, Tensor({1, 2, 1, 1})); });
    rejects([&] { conv2d_out(out, x, Tensor({1, 1, 1, 3})); });
    rejects([&] { conv2d_out(out, w, w); });
    rejects([&] { conv2d_out(out, x, w, &x); });
    rejects([&] { conv2d_out(out, Tensor({1, 2}), w); });
    rejects([&] { conv2d_out(out, Tensor({1, 1, 0, 2}), w); });
    rejects([&] { conv2d_out(out, x, Tensor(w.shape(), DataType::Int8)); });
    Conv2DOptions opts;
    opts.strides[0] = 0;
    rejects([&] { conv2d_out(out, x, w, nullptr, opts); });
    opts = {};
    opts.dilations[1] = -1;
    rejects([&] { conv2d_out(out, x, w, nullptr, opts); });
    opts = {};
    opts.pads[0] = -1;
    rejects([&] { conv2d_out(out, x, w, nullptr, opts); });
    opts.pads[0] = std::numeric_limits<int64_t>::max();
    rejects<std::overflow_error>([&] { conv2d_out(out, x, w, nullptr, opts); });
    opts = {};
    opts.dilations[1] = std::numeric_limits<int64_t>::max();
    rejects<std::overflow_error>([&] { conv2d_out(out, x, x, nullptr, opts); });
    assert(out.at(0) == -9 && out.at(1) == -9);

    auto backing = Tensor::from_vector({1, 1, 1, 4}, {1, 2, 3, 4});
    const auto input = backing.view({4}).narrow(0, 0, 2).view(x.shape());
    auto partial = backing.view({4}).narrow(0, 1, 2).view(x.shape());
    auto stepped = backing.slice(3, 0, 4, 2);
    rejects([&] { conv2d_out(partial, input, w); });
    rejects([&] { conv2d_out(stepped, x, w); });
    assert(backing.at(1) == 2 && backing.at(2) == 3);
    auto disjoint = backing.view({4}).narrow(0, 2, 2).view(x.shape());
    conv2d_out(disjoint, input, w);
    assert(backing.at(2) == 2 && backing.at(3) == 4);
}

} // namespace

int main() {
    hand_calculated();
    strided_operands();
    validation();
}
