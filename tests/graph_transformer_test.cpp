#include "tinyinfer/tinyinfer.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

int main() {
    using namespace tinyinfer;
    const auto dir = std::filesystem::path(TINYINFER_TEST_SOURCE_DIR) / "fixtures";
    const auto model = onnx::OnnxImporter{}.load(dir / "graph_transformer.onnx");
    std::ifstream golden(dir / "graph_transformer.golden");
    CpuBackend backend;
    Executor executor(backend);
    ExecutionContext ordinary(model.graph());
    CpuExecutionPlan plan(model);
    auto prepared = plan.create_context();
    const auto rewritten = optimizer::GemmActivationFusionPass{}.run(model);
    const CpuExecutionPlan fused_plan(rewritten.model);
    if (rewritten.pass_statistics.front().nodes_rewritten != 1 ||
        fused_plan.steps().size() + 1 != plan.steps().size())
        throw std::runtime_error("expected exactly one FFN MatMul + ReLU rewrite");
    auto fused = fused_plan.create_context();
    auto registers =
        CpuExecutionPlan(rewritten.model, {CpuGemmEpilogueMode::Fused}).create_context();
    CpuExecutionPlanOptions options;
    options.enable_width4_layer_norm = false;
    auto add_only = CpuExecutionPlan(model, options).create_context();
    options.enable_contiguous_add = false;
    auto baseline = CpuExecutionPlan(model, options).create_context();
    std::array<float, 15> original{};
    for (int sample = 0; sample < 3; ++sample) {
        auto tokens = Tensor::from_vector({3, 5}, std::vector<float>(15));
        for (int t = 0; t < 3; ++t) {
            int id;
            if (!(golden >> id) || id < 0 || id >= 5)
                throw std::runtime_error("bad fixture token");
            tokens.at({t, id}) = 1;
        }
        ordinary.bind_input(model.input_id("tokens"), tokens);
        for (auto* ctx : {&fused, &registers}) {
            ctx->bind_input("tokens", tokens);
            ctx->run();
        }
        add_only.bind_input("tokens", tokens);
        add_only.run();
        baseline.bind_input("tokens", tokens);
        baseline.run();
        prepared.bind_input("tokens", std::move(tokens));
        executor.run(model.graph(), ordinary);
        prepared.run();
        if (prepared.contiguous_add_count() != 4U * (sample + 1) || baseline.contiguous_add_count())
            throw std::runtime_error("unexpected Transformer Add dispatch");
        if (prepared.width4_layer_norm_count() != 3U * (sample + 1) ||
            add_only.width4_layer_norm_count() ||
            add_only.contiguous_add_count() != 4U * (sample + 1))
            throw std::runtime_error("unexpected Transformer LayerNorm dispatch");
        if (registers.fused_gemm_count() != registers.run_count())
            throw std::runtime_error("FFN register fusion did not execute");
        for (const auto& entry : std::vector<std::pair<std::string, Shape>>{
                 {"attention", {3, 3}}, {"block_output", {3, 4}}, {"logits", {3, 5}}}) {
            const auto& plain = ordinary.output(model.output_id(entry.first));
            const auto auto_fused = fused.output(entry.first);
            const auto reg_fused = registers.output(entry.first);
            const auto cached = prepared.output(entry.first);
            const auto stock_norm = add_only.output(entry.first);
            const auto stock = baseline.output(entry.first);
            if (auto_fused.shape() != entry.second || reg_fused.shape() != entry.second ||
                stock.shape() != entry.second || plain.shape() != entry.second ||
                cached.shape() != entry.second)
                throw std::runtime_error(entry.first + " shape mismatch");
            for (size_t i = 0; i < plain.numel(); ++i) {
                if (stock_norm.at(i) != cached.at(i) || stock.at(i) != cached.at(i))
                    throw std::runtime_error(entry.first + " changed");
                float expected;
                if (!(golden >> expected))
                    throw std::runtime_error("missing reference output");
                const float tolerance = 1e-5F * (1 + std::abs(expected));
                for (float value : {auto_fused.at(i), reg_fused.at(i)})
                    if (!(std::abs(value - cached.at(i)) <= tolerance))
                        throw std::runtime_error(entry.first + " changed after FFN fusion");
                for (float value : {plain.at(i), cached.at(i), auto_fused.at(i), reg_fused.at(i)})
                    if (!(std::abs(value - expected) <= tolerance))
                        throw std::runtime_error(entry.first + " differs from ONNX at " +
                                                 std::to_string(i));
                if (entry.first == "logits") {
                    if (sample == 0)
                        original[i] = plain.at(i);
                    if (sample == 1 && i < 10 && plain.at(i) != original[i])
                        throw std::runtime_error("future token affected prefix logits");
                }
            }
        }
    }
    std::string extra;
    if (golden >> extra)
        throw std::runtime_error("unexpected reference output");
}
