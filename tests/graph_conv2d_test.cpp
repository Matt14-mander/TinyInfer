#include "tinyinfer/tinyinfer.h"

#include <algorithm>
#include <stdexcept>

using namespace tinyinfer;

namespace {
const Shape input_shape{2, 2, 3, 4};
const Shape weight_shape{2, 2, 2, 2};
const Shape result_shape{2, 2, 2, 4};
const NodeAttributes geometry{{"pads", Shape{1, 0, 0, 2}},
                              {"strides", Shape{2, 1}},
                              {"dilations", Shape{1, 2}},
                              {"kernel_shape", Shape{2, 2}}};

Tensor series(const Shape& shape, int seed) {
    Tensor tensor(shape);
    for (std::size_t i = 0; i < tensor.numel(); ++i)
        tensor.at(i) = static_cast<int>((i * 7 + seed) % 13) - 6;
    return tensor;
}

// Independent scatter reference: distribute each input pixel to matching
// output positions. All values and sums in this fixture are exact FP32 integers.
Tensor reference(const Tensor& x, const Tensor& w, const Tensor* bias) {
    Tensor expected(result_shape);
    for (int n = 0; n < 2; ++n)
        for (int o = 0; o < 2; ++o) {
            for (int r = 0; r < 2; ++r)
                for (int s = 0; s < 4; ++s)
                    expected.at({n, o, r, s}) = bias ? bias->at(o) : 0;
            for (int c = 0; c < 2; ++c)
                for (int y = 0; y < 3; ++y)
                    for (int col = 0; col < 4; ++col)
                        for (int ky = 0; ky < 2; ++ky)
                            for (int kx = 0; kx < 2; ++kx) {
                                const int r = y + 1 - ky;
                                const int s = col - 2 * kx;
                                if (r % 2 == 0 && r / 2 < 2 && s >= 0)
                                    expected.at({n, o, r / 2, s}) +=
                                        x.at({n, c, y, col}) * w.at({o, c, ky, kx});
                            }
        }
    return expected;
}

void check(const Tensor& actual, const Tensor& expected, bool relu) {
    if (actual.shape() != result_shape || actual.dtype() != DataType::Float32)
        throw std::runtime_error("Conv graph output spec differs");
    for (std::size_t i = 0; i < actual.numel(); ++i) {
        const float value = expected.at(i);
        if (actual.at(i) != (relu ? std::max(0.0F, value) : value))
            throw std::runtime_error("Conv graph differs from reference at " + std::to_string(i));
    }
}

void run_case(bool dynamic_weights) {
    auto weights = series(weight_shape, 4);
    const auto bias = Tensor::from_vector({2}, {3, -5});
    Graph graph;
    const auto x = graph.add_input("x", {input_shape, DataType::Float32});
    const auto w = dynamic_weights ? graph.add_input("w", {weight_shape, DataType::Float32})
                                   : graph.add_constant("w", weights);
    std::vector<Model::NamedValue> inputs{{"x", x}};
    std::vector<ValueId> operands{x, w};
    if (dynamic_weights)
        inputs.emplace_back("w", w);
    else
        operands.push_back(graph.add_constant("b", bias));
    const auto conv = graph.add_node("conv", OpType::Conv, operands, geometry);
    const auto raw = graph.node(conv).outputs.front();
    const auto relu = graph.add_node("relu", OpType::ReLU, {raw});
    const auto y = graph.node(relu).outputs.front();
    graph.mark_output(raw);
    graph.mark_output(y);
    const Model model(std::move(graph), std::move(inputs), {{"raw", raw}, {"y", y}});
    const CpuExecutionPlan plan(model);
    auto prepared = plan.create_context();
    auto independent = plan.create_context();
    CpuBackend cpu;
    Executor executor(cpu);
    ExecutionContext ordinary(model.graph());
    Tensor first_result;
    for (int run = 0; run < 3; ++run) {
        // Change input alone, then change weights alone on the dynamic path.
        auto data = series(input_shape, run == 0 ? 1 : 6);
        if (dynamic_weights && run != 1) {
            weights = series(weight_shape, run == 0 ? 4 : 9);
            ordinary.bind_input(w, weights);
            prepared.bind_input("w", weights);
        }
        ordinary.bind_input(x, data);
        prepared.bind_input("x", data);
        executor.run(model.graph(), ordinary);
        prepared.run();
        const auto expected = reference(data, weights, dynamic_weights ? nullptr : &bias);
        check(ordinary.output(raw), expected, false);
        check(ordinary.output(y), expected, true);
        check(prepared.output("raw"), expected, false);
        check(prepared.output("y"), expected, true);
        if (run == 0) {
            first_result = expected;
            independent.bind_input("x", data);
            if (dynamic_weights)
                independent.bind_input("w", weights);
            independent.run();
        }
        check(independent.output("y"), first_result, true);
    }
}

void rejects_attributes(NodeAttributes attrs) {
    try {
        infer_output_specs(OpType::Conv,
                           {{input_shape, DataType::Float32}, {weight_shape, DataType::Float32}},
                           attrs);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid Conv attributes accepted");
}
} // namespace

int main() {
    run_case(false);
    run_case(true);
    rejects_attributes({{"pads", Shape{0, 1}}});
    rejects_attributes({{"strides", Shape{0, 1}}});
    rejects_attributes({{"dilations", Shape{1, -1}}});
    rejects_attributes({{"kernel_shape", Shape{3, 2}}});
    rejects_attributes({{"group", std::int64_t{2}}});
    rejects_attributes({{"auto_pad", std::string("SAME_UPPER")}});
}
