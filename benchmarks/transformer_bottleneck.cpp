#include "tinyinfer/tinyinfer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace tinyinfer;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int repeats = 100;
template <class F> double elapsed_us(F&& fn) {
    const auto start = Clock::now();
    fn();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

template <class F> void report(const char* label, F&& run) {
    run(); // warm up
    std::vector<double> samples;
    for (int batch = 0; batch < 15; ++batch) {
        samples.push_back(elapsed_us([&] {
                              for (int i = 0; i < repeats; ++i)
                                  run();
                          }) /
                          repeats);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << label << " median_batch_us " << samples[samples.size() / 2] << '\n';
}

template <class F> void compare(const char* label, const char* candidate, F&& run) {
    // Alternate batch order to limit bias from temperature or frequency drift.
    std::vector<double> control, lowered;
    for (int batch = 0; batch < 16; ++batch) {
        for (int variant = 0; variant < 2; ++variant) {
            const bool specialize = (batch + variant) % 2;
            const auto us = elapsed_us([&] {
                for (int i = 0; i < repeats; ++i)
                    run(specialize);
            });
            if (batch)
                (specialize ? lowered : control).push_back(us / repeats);
        }
    }
    for (auto* values : {&control, &lowered})
        std::sort(values->begin(), values->end());
    std::cout << label << "_control median_batch_us " << control[7] << '\n'
              << label << candidate << " median_batch_us " << lowered[7] << '\n';
}

// Candidate for this fixture's [3,4] input, scale-only LayerNorm.
void fixture_layer_norm(const Node& node, ExecutionContext& ctx) {
    const auto& input = ctx.value(node.inputs.at(0));
    const auto& scale = ctx.value(node.inputs.at(1));
    if (node.inputs.size() != 2 || input.shape() != Shape{3, 4} || scale.shape() != Shape{4} ||
        !input.is_contiguous() || !scale.is_contiguous())
        throw std::runtime_error("unexpected fixture LayerNorm layout");
    const float epsilon = node.has_attribute("epsilon") ? node.attribute<float>("epsilon") : 1e-5F;
    const auto* x = input.data_f32();
    const auto* weight = scale.data_f32();
    auto* out = ctx.prepare_output(node.outputs[0]).data_f32();
    for (int row = 0; row < 3; ++row, x += 4, out += 4) {
        float mean = 0, variance = 0;
        for (int i = 0; i < 4; ++i)
            mean += x[i];
        mean /= 4;
        for (int i = 0; i < 4; ++i) {
            const float centered = x[i] - mean;
            variance += centered * centered;
        }
        const float inv = 1.0F / std::sqrt(variance / 4 + epsilon);
        for (int i = 0; i < 4; ++i)
            out[i] = (x[i] - mean) * inv * weight[i];
    }
}

// Fixture-only replay of the public prepared steps. Use the same packed kernel,
// arena and release schedule for both variants so only Add dispatch differs.
class Replay {
    const Graph& graph_;
    const CpuExecutionPlan& plan_;

public:
    Replay(const Graph& graph, const CpuExecutionPlan& plan)
        : graph_(graph), plan_(plan), ctx(graph, MemoryPlan(graph)), weights_(graph.size()) {
        for (const auto& step : plan.steps()) {
            if (step.path == CpuExecutionPath::PackedConstantRhs) {
                const auto& node = graph.node(step.node);
                if (node.op != OpType::MatMul)
                    throw std::runtime_error("unexpected packed fixture operator");
                weights_.at(node.id).emplace(graph.constant(node.inputs.at(1)));
            }
        }
    }

    ExecutionContext ctx;
    void run(bool lower_add, bool lower_norm = false, std::vector<double>* profile = nullptr) {
        ctx.require_all_inputs_bound();
        ctx.clear_intermediates();
        for (std::size_t i = 0; i < plan_.steps().size(); ++i) {
            const auto& node = graph_.node(plan_.steps()[i].node);
            auto execute = [&] {
                const auto& packed = weights_.at(node.id);
                if (packed) {
                    cpu::matmul_packed_simd(
                        ctx.value(node.inputs[0]), *packed, ctx.prepare_output(node.outputs[0]));
                } else if (lower_add && node.op == OpType::Add) {
                    const auto& lhs = ctx.value(node.inputs[0]);
                    const auto& rhs = ctx.value(node.inputs[1]);
                    if (lhs.shape() != rhs.shape() || !lhs.is_contiguous() || !rhs.is_contiguous())
                        throw std::runtime_error("unexpected fixture Add layout");
                    auto& out = ctx.prepare_output(node.outputs[0]);
                    const auto* a = lhs.data_f32();
                    const auto* b = rhs.data_f32();
                    auto* dst = out.data_f32();
                    const auto count = out.numel();
                    for (std::size_t j = 0; j < count; ++j)
                        dst[j] = a[j] + b[j];
                } else if (lower_norm && node.op == OpType::LayerNorm) {
                    fixture_layer_norm(node, ctx);
                } else {
                    registry_.execute(node, ctx);
                }
            };
            if (profile)
                profile->at(node.id) += elapsed_us(execute);
            else
                execute();
            ctx.release_after_step(i);
        }
    }

private:
    cpu::OperatorRegistry registry_;
    std::vector<std::optional<cpu::PackedMatMulRhs>> weights_;
};

void profile_prepared(const char* label, const CpuExecutionPlan& plan, CpuExecutionContext& ctx) {
    const auto initial_hits = ctx.contiguous_add_count();
    std::vector<double> step_us;
    std::vector<std::vector<double>> batches(plan.steps().size());
    for (int batch = 0; batch < 16; ++batch) {
        std::vector<double> totals(batches.size());
        for (int i = 0; i < repeats; ++i) {
            ctx.run_profiled(step_us);
            for (std::size_t j = 0; j < totals.size(); ++j)
                totals[j] += step_us.at(j);
        }
        if (batch) {
            for (std::size_t j = 0; j < totals.size(); ++j)
                batches[j].push_back(totals[j] / repeats);
        }
    }
    if (ctx.contiguous_add_count() - initial_hits != 4 * 16 * repeats)
        throw std::runtime_error("profile did not use all four contiguous Adds");
    for (std::size_t j = 0; j < batches.size(); ++j) {
        auto& samples = batches[j];
        std::sort(samples.begin(), samples.end());
        std::cout << label << " " << plan.steps()[j].node << " median_batch_us "
                  << samples[samples.size() / 2] << '\n';
    }
}

void check_row(const Tensor& logits, const Tensor& expected, int position) {
    for (int i = 0; i < 5; ++i) {
        const float ref = expected.at(position * 5 + i);
        if (!(std::abs(logits.at(i) - ref) <= 1e-5F * (1 + std::abs(ref))))
            throw std::runtime_error("logits mismatch");
    }
}
} // namespace

int main() {
    const auto path = std::filesystem::path(TINYINFER_PROJECT_SOURCE_DIR) /
                      "tests/fixtures/graph_transformer.onnx";
    const auto model = onnx::OnnxImporter{}.load(path);
    const auto& graph = model.graph();
    const std::vector<std::int32_t> ids{0, 2, 4};
    auto tokens = Tensor::from_vector({3, 5}, std::vector<float>(15));
    for (int i = 0; i < 3; ++i)
        tokens.at({i, ids[i]}) = 1;
    CpuBackend cpu;
    Executor executor(cpu);
    ExecutionContext ctx(graph);
    ctx.bind_input(model.input_id("tokens"), tokens);
    report("graph", [&] { executor.run(graph, ctx); });
    CpuExecutionPlan plan(model);
    auto prepared = plan.create_context();
    prepared.bind_input("tokens", tokens);
    const auto rewritten = optimizer::GemmActivationFusionPass{}.run(model);
    CpuExecutionPlan fused_plan(rewritten.model);
    if (rewritten.pass_statistics.front().nodes_rewritten != 1 ||
        fused_plan.steps().size() + 1 != plan.steps().size())
        throw std::runtime_error("unexpected FFN graph rewrite");
    auto fused = fused_plan.create_context();
    auto registers =
        CpuExecutionPlan(rewritten.model, {CpuGemmEpilogueMode::Fused}).create_context();
    fused.bind_input("tokens", tokens);
    registers.bind_input("tokens", tokens);
    compare("ffn", "_graph_auto", [&](bool enabled) { (enabled ? fused : prepared).run(); });
    compare(
        "ffn_epilogue", "_register", [&](bool enabled) { (enabled ? registers : fused).run(); });
    for (auto* ctx : {&prepared, &fused, &registers}) {
        if (ctx->contiguous_add_count() != 4 * ctx->run_count() ||
            ctx->width4_layer_norm_count() != 3 * ctx->run_count())
            throw std::runtime_error("FFN comparison lost Add or LayerNorm specialization");
    }
    if (registers.fused_gemm_count() != registers.run_count())
        throw std::runtime_error("FFN register fusion did not execute");
    std::cout << "ffn_auto register_hits " << fused.fused_gemm_count() << " specialized_hits "
              << fused.specialized_gemm_count() << " runs " << fused.run_count()
              << " activation_bytes " << plan.activation_bytes() << " -> "
              << fused_plan.activation_bytes() << '\n';
    CpuExecutionPlanOptions options;
    options.enable_width4_layer_norm = false;
    CpuExecutionPlan add_plan(model, options);
    auto add_only = add_plan.create_context();
    add_only.bind_input("tokens", tokens);
    options.enable_contiguous_add = false;
    auto baseline = CpuExecutionPlan(model, options).create_context();
    baseline.bind_input("tokens", tokens);
    compare("prepared", "_static_add", [&](bool specialize) {
        (specialize ? add_only : baseline).run();
    });
    compare("prepared_add_on", "_width4_norm", [&](bool specialize) {
        (specialize ? prepared : add_only).run();
    });
    if (prepared.width4_layer_norm_count() != 3 * prepared.run_count() ||
        add_only.width4_layer_norm_count() != 0 ||
        add_only.contiguous_add_count() != 4 * add_only.run_count())
        throw std::runtime_error("unexpected LayerNorm comparison dispatch");
    if (prepared.contiguous_add_count() != 4 * prepared.run_count() ||
        baseline.contiguous_add_count() != 0)
        throw std::runtime_error("unexpected prepared Add dispatch");
    const auto ref = prepared.output("logits");
    profile_prepared("prepared_node", add_plan, add_only);
    profile_prepared("prepared_norm_node", plan, prepared);
    for (const auto* name : {"attention", "block_output", "logits"}) {
        const auto stock = baseline.output(name);
        const auto profiled = prepared.output(name);
        if (stock.shape() != profiled.shape())
            throw std::runtime_error("profiled output shape mismatch");
        for (std::size_t i = 0; i < stock.numel(); ++i)
            if (stock.at(i) != profiled.at(i))
                throw std::runtime_error("profiled output mismatch");
    }
    cpu::DecoderPlan decoder(graph);
    auto seq = decoder.create_context();
    auto prefix = decoder.create_context();
    const std::vector<std::int32_t> pair{0, 2};
    check_row(seq.prefill(ids), ref, 2);
    check_row(prefix.prefill(pair), ref, 1);
    check_row(prefix.decode(4), ref, 2);
    report("prefill3_including_reset", [&] {
        seq.reset();
        seq.prefill(ids);
    });
    // Stage independent identical prefixes outside each decode timing window.
    std::vector<double> decode;
    for (int batch = 0; batch < 16; ++batch) {
        std::vector<std::unique_ptr<cpu::DecodeContext>> contexts;
        for (int i = 0; i < repeats; ++i) {
            contexts.emplace_back(new cpu::DecodeContext(decoder.create_context()));
            contexts.back()->prefill(pair);
        }
        const auto us = elapsed_us([&] {
            for (auto& context : contexts)
                context->decode(4);
        });
        if (batch)
            decode.push_back(us / repeats);
    }
    std::sort(decode.begin(), decode.end());
    std::cout << "decode_after2 median_batch_us " << decode[decode.size() / 2] << '\n';
    Replay replay(graph, plan);
    // Verify every public Graph output of both variants against the ONNX oracle.
    std::ifstream golden(path.parent_path() / "graph_transformer.golden");
    for (int sample = 0; sample < 3; ++sample) {
        auto input = Tensor::from_vector({3, 5}, std::vector<float>(15));
        for (int row = 0; row < 3; ++row) {
            int id;
            if (!(golden >> id) || id < 0 || id >= 5)
                throw std::runtime_error("bad token");
            input.at({row, id}) = 1;
        }
        replay.ctx.bind_input(model.input_id("tokens"), input);
        std::vector<float> expected(9 + 12 + 15);
        for (auto& value : expected)
            if (!(golden >> value))
                throw std::runtime_error("missing golden output");
        for (int variant = 0; variant < 3; ++variant) {
            replay.run(variant >= 1, variant == 2);
            std::size_t offset = 0;
            for (const auto* name : {"attention", "block_output", "logits"}) {
                const auto& out = replay.ctx.output(model.output_id(name));
                for (std::size_t j = 0; j < out.numel(); ++j) {
                    const auto value = expected.at(offset++);
                    if (!(std::abs(out.at(j) - value) <= 1e-5F * (1 + std::abs(value))))
                        throw std::runtime_error("replay differs from ONNX reference");
                }
            }
            if (offset != expected.size())
                throw std::runtime_error("bad output size");
        }
    }
    replay.ctx.bind_input(model.input_id("tokens"), tokens);
    compare("replay", "_static_add", [&](bool specialize) { replay.run(specialize); });
    compare(
        "replay_add_on", "_width4_norm", [&](bool specialize) { replay.run(true, specialize); });
    std::vector<double> profile(graph.size());
    for (int i = 0; i < repeats; ++i)
        replay.run(false, false, &profile);
    for (const auto& node : graph.nodes())
        std::cout << graph.value(node.outputs[0]).name << " node_mean_us "
                  << profile.at(node.id) / repeats << '\n';
    std::cout << "prepared_activation_bytes " << plan.activation_bytes() << '\n';
}
