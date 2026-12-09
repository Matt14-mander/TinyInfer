#include "tinyinfer/tinyinfer.h"

#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>

using namespace tinyinfer;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void close(float actual, double expected) {
    require(std::abs(actual - expected) <= 1e-6 * (1 + std::abs(expected)), "wrong decoder op result");
}

template<class F>
void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

void normalization() {
    auto x = Tensor::from_vector({2, 3, 2}, {1, 0, -2, 0, 3, 0, 4, 6, 5, 7, 6, 8});
    x.transpose(1, 2);
    auto w = Tensor::from_vector({6}, {1, 99, -2, 99, 0.5f, 99}).slice(0, 0, 6, 2);
    auto y = ops::rms_norm(x, w, 0.25f);
    require(y.shape() == x.shape(), "wrong RMSNorm shape");
    auto inplace = x;
    ops::rms_norm_out(inplace, inplace, w, 0.25f);
    for (int row = 0; row < 4; ++row) {
        double sum = 0;
        for (int j = 0; j < 3; ++j) sum += std::pow(x.at({row / 2, row % 2, j}), 2);
        for (int j = 0; j < 3; ++j) {
            const auto i = row * 3 + j;
            const double expected = x.at({row / 2, row % 2, j}) * w.at({j}) / std::sqrt(sum / 3 + 0.25);
            close(y.at(i), expected);
            close(inplace.at(i), expected);
        }
    }
    auto large = Tensor::from_vector({1}, {1e30f});
    close(ops::rms_norm(large, Tensor::from_vector({1}, {2})).at(0), 2);
    require(!ops::rms_norm(Tensor({0, 3}), w).numel(), "empty batch");
}

void activations() {
    auto gate = Tensor::from_vector({3, 2}, {-100, 0, -2, 1, 2, 100});
    gate.transpose(0, 1);
    auto up = Tensor::from_vector({2, 6}, {1, 9, -3, 9, 2, 9, 4, 9, -5, 9, 0, 9})
                  .slice(1, 0, 6, 2);
    auto a = ops::silu(gate);
    auto b = ops::swiglu(gate, up);
    auto gate_copy = gate;
    auto up_copy = up;
    ops::swiglu_out(gate_copy, gate_copy, up);
    ops::swiglu_out(up_copy, gate, up_copy);
    for (int i = 0; i < 6; ++i) {
        const double x = gate.at({i / 3, i % 3});
        const double expected = x / (1 + std::exp(-x));
        close(a.at(i), expected);
        close(b.at(i), expected * up.at({i / 3, i % 3}));
        close(gate_copy.at(i), expected * up.at({i / 3, i % 3}));
        close(up_copy.at(i), expected * up.at({i / 3, i % 3}));
    }
    require(a.at(0) < 0, "negative SiLU tail lost");
    require(!ops::swiglu(Tensor({0}), Tensor({0})).numel(), "empty activation");
}

void workspace() {
    Tensor arena({9});
    auto x = arena.narrow(0, 0, 3);
    auto y = arena.narrow(0, 3, 3);
    auto w = arena.narrow(0, 6, 3);
    const auto* data = y.data();
    for (int step = 1; step <= 5; ++step) {
        for (int i = 0; i < 3; ++i) {
            x.at(i) = float(step);
            w.at(i) = float(i + 1);
        }
        ops::rms_norm_out(y, x, w);
        ops::silu_out(y, y);
        ops::swiglu_out(y, y, x);
        require(y.data() == data, "workspace replaced");
        for (int i = 0; i < 3; ++i) {
            const double z = step * (i + 1) / std::sqrt(step * step + 1e-5);
            const double activated = z / (1 + std::exp(-z));
            close(arena.at(3 + i), step * activated / (1 + std::exp(-activated)));
        }
    }
    auto shifted = arena.narrow(0, 1, 3);
    const auto before = arena;
    rejects([&]{ ops::silu_out(shifted, x); });
    rejects([&]{ ops::swiglu_out(shifted, w, x); });
    rejects([&]{ ops::rms_norm_out(shifted, x, w); });
    rejects([&]{ ops::rms_norm_out(w, x, w); });
    for (std::size_t i = 0; i < arena.numel(); ++i) close(arena.at(i), before.at(i));
}

void invalid_inputs() {
    Tensor x({2, 3}), w({3}), bad({2, 3}, DataType::Int32), out({3, 2});
    out.transpose(0, 1);
    rejects([&]{ ops::rms_norm(Tensor(), w); });
    rejects([&]{ ops::rms_norm(Tensor({2, 0}), Tensor({0})); });
    rejects([&]{ ops::rms_norm(x, Tensor({1, 3})); });
    rejects([&]{ ops::rms_norm(x, Tensor({3}, DataType::Int32)); });
    for (float eps : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()})
        rejects([&]{ ops::rms_norm(x, w, eps); });
    rejects([&]{ ops::silu(bad); });
    rejects([&]{ ops::swiglu(x, bad); });
    rejects([&]{ ops::swiglu(x, w); });
    rejects([&]{ ops::silu_out(w, x); });
    rejects([&]{ ops::swiglu_out(bad, x, x); });
    rejects([&]{ ops::rms_norm_out(out, x, w); });
    rejects([&]{ ops::silu_out(out, x); });
    rejects([&]{ ops::swiglu_out(out, x, x); });
}
}  // namespace

int main() try {
    normalization();
    activations();
    workspace();
    invalid_inputs();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
