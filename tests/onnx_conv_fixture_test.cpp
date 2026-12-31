#include "tinyinfer/model/onnx/protobuf_model_parser.h"
#include "tinyinfer/tinyinfer.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace tinyinfer;

namespace {
void compare(const Tensor& actual, const Tensor& expected, const std::string& label) {
    if (actual.dtype() != DataType::Float32 || actual.shape() != expected.shape())
        throw std::runtime_error(label + ": unexpected output metadata");
    for (std::size_t i = 0; i < expected.numel(); ++i) {
        // Fixture inputs and weights are small binary fractions with exactly representable sums.
        if (actual.at(i) != expected.at(i))
            throw std::runtime_error(label + ": ONNX reference mismatch at " + std::to_string(i));
    }
}

Tensor read_tensor(std::istream& golden, const Shape& shape) {
    Tensor tensor(shape);
    for (std::size_t i = 0; i < tensor.numel(); ++i)
        if (!(golden >> tensor.at(i)))
            throw std::runtime_error("incomplete Conv fixture data");
    return tensor;
}

void expect_error(const onnx::ModelProto& proto,
                  onnx::OnnxImportStage stage,
                  const std::string& reason) {
    try {
        onnx::OnnxImporter{}.import_model(proto);
    } catch (const onnx::OnnxImportError& error) {
        const auto& diag = error.diagnostic();
        if (diag.stage == stage && diag.node_name == "conv" && diag.op_type == "Conv" &&
            diag.message.find(reason) != std::string::npos)
            return;
        throw;
    }
    throw std::runtime_error("invalid Conv accepted: " + reason);
}

void check_rejections(const onnx::ModelProto& fixture) {
    using Stage = onnx::OnnxImportStage;
    for (auto version : {16, 18}) {
        auto proto = fixture;
        proto.opset_version = version;
        expect_error(proto, Stage::OperatorTranslation, "opset");
    }
    auto proto = fixture;
    proto.graph.nodes[0].attributes["group"] = std::int64_t{2};
    expect_error(proto, Stage::ShapeInference, "group");
    proto = fixture;
    proto.graph.nodes[0].attributes["auto_pad"] = std::string("SAME_UPPER");
    expect_error(proto, Stage::ShapeInference, "pads");
    proto = fixture;
    proto.graph.inputs[0].spec.shape[1] = 1;
    expect_error(proto, Stage::ShapeInference, "channels");
    proto = fixture;
    proto.graph.nodes[0].inputs[2].clear();
    expect_error(proto, Stage::GraphImport, "empty");
}
} // namespace

int main() {
    const auto directory = std::filesystem::path(TINYINFER_TEST_SOURCE_DIR) / "fixtures";
    const auto path = directory / "conv_relu.onnx";
    const auto model = onnx::OnnxImporter{}.load(path);
    if (model.inputs().size() != 1 || model.outputs().size() != 2 || model.graph().size() != 2 ||
        model.graph().node(0).op != OpType::Conv || model.graph().node(1).op != OpType::ReLU)
        throw std::runtime_error("unexpected imported Conv -> ReLU graph");

    CpuBackend cpu;
    Executor executor(cpu);
    ExecutionContext ordinary(model.graph());
    CpuExecutionPlan plan(model);
    auto prepared = plan.create_context();
    std::ifstream golden(directory / "conv_relu.golden");
    for (int sample = 0; sample < 2; ++sample) {
        auto x = read_tensor(golden, {2, 2, 4, 5});
        ordinary.bind_input(model.input_id("x"), x);
        prepared.bind_input("x", std::move(x));
        executor.run(model.graph(), ordinary);
        prepared.run();
        for (const auto* name : {"raw", "y"}) {
            const auto expected = read_tensor(golden, {2, 3, 2, 6});
            compare(
                ordinary.output(model.output_id(name)), expected, std::string("Executor/") + name);
            compare(prepared.output(name), expected, std::string("Prepared/") + name);
        }
    }
    std::string extra;
    if (golden >> extra)
        throw std::runtime_error("unexpected trailing fixture data");
    check_rejections(onnx::ProtobufModelParser{}.parse(path));
}
