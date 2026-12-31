#include "../src/backend/cpu/int4_probe.h"
#include "../src/backend/cpu/spin_history.h"
#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include "tinyinfer/tinyinfer.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace tinyinfer;

namespace {
using Tokens = std::vector<std::int32_t>;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

Tensor full_logits(const Model& model, const Tokens& ids, std::istream* golden = nullptr) {
    ExecutionContext context(model.graph());
    const auto shape = model.graph().value(model.input_id("tokens")).spec.shape;
    auto input = Tensor::from_vector(shape, std::vector<float>(TensorLayout(shape).numel()));
    for (std::int64_t i = 0; i < shape[0]; ++i)
        input.at({i, ids.at(i)}) = 1;
    context.bind_input(model.input_id("tokens"), std::move(input));
    CpuBackend backend;
    Executor(backend).run(model.graph(), context);
    if (golden) {
        for (const auto* name : {"attention", "block_output", "logits"}) {
            const auto& output = context.output(model.output_id(name));
            for (std::size_t i = 0; i < output.numel(); ++i) {
                float ref;
                if (!(*golden >> ref))
                    throw std::runtime_error("missing ONNX reference");
                if (!(std::abs(output.at(i) - ref) <= 1e-5F * (1 + std::abs(ref))))
                    throw std::runtime_error(std::string(name) + " differs from ONNX reference");
            }
        }
    }
    return context.output(model.output_id("logits"));
}

void check_row(const Tensor& actual, const Tensor& full, std::int64_t position) {
    require(actual.shape() == Shape{full.shape()[1]}, "wrong logits shape");
    for (std::int64_t i = 0; i < full.shape()[1]; ++i) {
        const float ref = full.at({position, i});
        require(std::abs(actual.at(i) - ref) <= 1e-5F * (1 + std::abs(ref)),
                "incremental logits differ");
    }
}

template <class Error, class F> void rejects(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected incremental decoder exception");
}

class FailNextAllocation final : public Allocator {
public:
    bool armed = false;
    std::size_t calls = 0, live = 0;
    std::string_view name() const noexcept override {
        return "decoder-test";
    }
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        if (armed) {
            armed = false;
            throw std::bad_alloc();
        }
        auto* p = default_allocator()->allocate(bytes, alignment);
        ++calls;
        live += bytes;
        return p;
    }
    void deallocate(void* p, std::size_t bytes, std::size_t alignment) noexcept override {
        live -= bytes;
        default_allocator()->deallocate(p, bytes, alignment);
    }
};

void splits(const cpu::DecoderPlan& plan,
            const Tokens& ids,
            const Tensor& full,
            std::size_t layers = 1,
            std::int64_t chunk = cpu::DecoderPlan::default_chunk_size) {
    for (std::size_t prompt = 1; prompt <= ids.size(); ++prompt) {
        auto ctx = plan.create_context(default_allocator(), chunk);
        const auto first = ctx.prefill({ids.begin(), ids.begin() + prompt});
        check_row(first, full, prompt - 1);
        require(ctx.length() == prompt, "incorrect decoder state");
        require(ctx.projected_rows() == layers * ctx.length(), "incorrect decoder state");
        for (std::size_t t = prompt; t < ids.size(); ++t) {
            check_row(ctx.decode(ids[t]), full, t);
            require(ctx.length() == t + 1, "incorrect decoder state");
            require(ctx.projected_rows() == layers * ctx.length(), "incorrect decoder state");
        }
        rejects<std::length_error>([&] { ctx.decode(0); });
        require(ctx.length() == ids.size(), "overflow changed length");
        ctx.reset();
        check_row(first, full, prompt - 1);
    }
}

void retry_and_isolation(const Model& model,
                         const cpu::DecoderPlan& plan,
                         const Tokens& ids_a,
                         const Tokens& ids_b) {
    const auto full_a = full_logits(model, ids_a);
    const auto full_b = full_logits(model, ids_b);
    const auto alloc = std::make_shared<FailNextAllocation>();
    auto a = plan.create_context(alloc);
    auto b = plan.create_context();
    rejects<std::logic_error>([&] { a.decode(0); });
    rejects<std::invalid_argument>([&] { a.prefill({}); });
    rejects<std::invalid_argument>(
        [&] { a.prefill({0, static_cast<std::int32_t>(full_a.shape()[1])}); });
    rejects<std::length_error>([&] { a.prefill(Tokens(ids_a.size() + 1, 0)); });
    require(a.length() == 0 && a.projected_rows() == 0, "incorrect decoder state");

    alloc->armed = true;
    rejects<std::bad_alloc>([&] { a.prefill({ids_b[0], ids_b[1]}); });
    require(a.length() == 0 && a.projected_rows() == 2, "incorrect decoder state");
    const auto first_a = a.prefill({ids_a[0]});
    check_row(first_a, full_a, 0);
    check_row(b.prefill({ids_b[0], ids_b[1]}), full_b, 1);
    rejects<std::logic_error>([&] { a.prefill({0}); });
    rejects<std::invalid_argument>([&] { a.decode(-1); });
    require(a.length() == 1 && a.projected_rows() == 3, "incorrect decoder state");

    alloc->armed = true;
    rejects<std::bad_alloc>([&] { a.decode(0); });
    require(a.length() == 1 && a.projected_rows() == 4, "incorrect decoder state");
    for (std::size_t i = 1; i < ids_a.size(); ++i)
        check_row(a.decode(ids_a[i]), full_a, i);
    a.reset();
    a.reset();
    require(a.length() == 0, "incorrect decoder state");
    check_row(a.prefill(ids_b), full_b, ids_b.size() - 1);
    for (std::size_t i = 2; i < ids_b.size(); ++i)
        check_row(b.decode(ids_b[i]), full_b, i);
    check_row(first_a, full_a, 0);
}

// Wrap the real store to verify the decoder protocol, including failures
// after earlier chunks have already written their keys and values.
struct ObservedKv final : cpu::DecoderKvStorage {
    explicit ObservedKv(cpu::DecoderKvLayout layout) : dense(cpu::make_dense_decoder_kv(layout)) {}
    std::unique_ptr<cpu::DecoderKvStorage> dense;
    std::size_t committed = 0, end = 0, begins = 0, commits = 0, rollbacks = 0;
    mutable std::int64_t visible = 0;
    bool fail_begin = false, fail_read = false;
    const ObservedKv* peer = nullptr;
    std::vector<std::size_t>* layers = nullptr;
    cpu::DecoderKvSegments injected{};
    cpu::DecoderKvSegments segments(std::size_t, std::int64_t) const override {
        return injected;
    }

    cpu::DecoderKvLayout layout() const noexcept override {
        return dense->layout();
    }
    void begin_append(std::size_t start, const std::int32_t*, std::size_t count) override {
        require(start == committed && !end, "unexpected KV transaction");
        ++begins;
        if (fail_begin)
            throw std::bad_alloc();
        end = start + count;
        visible = static_cast<std::int64_t>(start);
    }
    cpu::DecoderKvRows
    writable(std::size_t layer, std::int64_t start, std::int64_t count) override {
        if (peer)
            require(peer->end != 0, "batch did not stage every row");
        if (layers)
            layers->push_back(layer);
        if (layer)
            visible = start;
        require(start == visible && static_cast<std::size_t>(start + count) <= end,
                "KV write outside transaction");
        return dense->writable(layer, start, count);
    }
    cpu::DecoderKvRows prefix(std::size_t layer, std::int64_t rows) const override {
        require(rows == ++visible, "noncausal KV read");
        if (fail_read && rows == static_cast<std::int64_t>(end))
            throw std::bad_alloc();
        return dense->prefix(layer, rows);
    }
    void commit() noexcept override {
        ++commits;
        committed = end;
        end = 0;
    }
    void rollback() noexcept override {
        ++rollbacks;
        end = 0;
    }
    void reset() noexcept override {
        committed = end = 0;
    }
};

void batch_protocol(const cpu::DecoderPlan& plan, const Tokens& ids, bool gemm = false) {
    auto first = std::make_unique<ObservedKv>(plan.kv_layout());
    auto second = std::make_unique<ObservedKv>(plan.kv_layout());
    auto* x = first.get();
    auto* y = second.get();
    auto a = plan.create_context_with_kv(std::move(first));
    auto b = plan.create_context_with_kv(std::move(second));
    cpu::DecodeBatchWorkspace batch;
    rejects<std::invalid_argument>([&] { batch.decode({{&a, 0}, {&b, 0}}); });
    a.prefill({ids[0]});
    b.prefill({ids[1]});
    rejects<std::invalid_argument>([&] { batch.decode({{&a, 0}, {&a, 0}}); });
    rejects<std::invalid_argument>([&] { batch.decode({{&a, 0}, {&b, -1}}); });
    require(x->begins == 1 && y->begins == 1, "invalid batch reached KV");
    std::vector<std::size_t> order;
    if (gemm) {
        x->peer = y;
        y->peer = x;
        x->layers = y->layers = &order;
    }
    y->fail_begin = true;
    rejects<std::bad_alloc>([&] { batch.decode({{&a, 0}, {&b, 0}}); });
    require(x->rollbacks == 1 && !y->rollbacks, "failed begin rollback");
    y->fail_begin = false;
    y->fail_read = true;
    cpu::DecodeBatchProfile trace;
    trace.outer.chunks = 42;
    rejects<std::bad_alloc>([&] { batch.decode({{&a, 0}, {&b, 0}}, &trace); });
    require(trace.layers.empty() && trace.outer.chunks == 42, "failed batch published timing");
    require(x->rollbacks == 2 && y->rollbacks == 1 && a.length() == 1 && b.length() == 1 &&
                x->committed == 1 && y->committed == 1,
            "batch failure leaked history");
    y->fail_read = false;
    order.clear();
    const auto* result = batch.decode({{&b, ids[0]}, {&a, ids[1]}}, &trace);
    require(trace.layers.size() == plan.kv_layout().layers &&
                trace.outer.chunks == (gemm ? 1u : 2u),
            "batch timing shape");
    if (gemm) {
        require(trace.outer.activation_quantizations == 1, "missing head quantization");
        for (const auto& layer : trace.layers)
            require(layer.activation_quantizations == 4, "incorrect per-layer profile");
    }
    if (gemm) {
        require(order.size() == 2 * plan.kv_layout().layers, "missing batched layers");
        for (std::size_t i = 0; i < order.size(); ++i)
            require(order[i] == i / 2, "expected layer-major KV writes");
    }
    auto ref = plan.create_context();
    const auto b_row = ref.prefill({ids[1], ids[0]});
    ref.reset();
    const auto a_row = ref.prefill({ids[0], ids[1]});
    require(!std::memcmp(result, b_row.data(), b_row.size_bytes()) &&
                !std::memcmp(result + b_row.numel(), a_row.data(), a_row.size_bytes()) &&
                x->commits == 2 && y->commits == 2 && batch.capacity() == 2,
            "batch retry or order");
    if (!gemm)
        return;

    a.reset();
    b.reset();
    const std::vector<cpu::PrefillBatchChunk> chunks{{&a, ids.data(), 2}, {&b, ids.data() + 1, 1}};
    rejects<std::invalid_argument>([&] { batch.prefill({chunks[0], chunks[0]}); });
    rejects<std::invalid_argument>([&] { batch.prefill({chunks[0], {&b, nullptr, 1}}); });
    rejects<std::length_error>(
        [&] { batch.prefill({{&a, ids.data(), std::size_t(plan.context_limit()) + 1}}); });
    y->fail_begin = true;
    rejects<std::bad_alloc>([&] { batch.prefill(chunks, &trace); });
    require(x->rollbacks == 3 && y->rollbacks == 1 && !x->end, "prefill begin rollback");
    y->fail_begin = false;
    y->fail_read = true;
    rejects<std::bad_alloc>([&] { batch.prefill(chunks, &trace); });
    require(!a.length() && !b.length() && !x->committed && !y->committed && x->rollbacks == 4 &&
                y->rollbacks == 2 && trace.offsets.empty(),
            "prefill read rollback");
    y->fail_read = false;
    order.clear();
    result = batch.prefill(chunks, &trace);
    ref.reset();
    const auto single = ref.prefill({ids[1]});
    require(!std::memcmp(result, a_row.data(), a_row.size_bytes()) &&
                !std::memcmp(result + a_row.numel(), single.data(), single.size_bytes()) &&
                trace.offsets == std::vector<std::size_t>({0, 2, 3}) && trace.outer.chunks == 1 &&
                batch.capacity() == 3 && x->committed == 2 && y->committed == 1,
            "ragged retry or offsets");
    require(order.size() == 2 * plan.kv_layout().layers, "missing ragged layers");
    for (std::size_t i = 0; i < order.size(); ++i)
        require(order[i] == i / 2 && trace.layers[i / 2].activation_quantizations == 4,
                "expected layer-major packed prefill");
}

void storage_protocol(const cpu::DecoderPlan& plan, const Tokens& ids, const Tensor& full) {
    const auto layout = plan.kv_layout();
    require(layout.dense_bytes() == plan.dense_kv_bytes(), "KV budget differs");
    rejects<std::invalid_argument>([&] { plan.create_context_with_kv(nullptr); });
    for (int field = 0; field < 3; ++field) {
        auto bad = layout;
        if (field == 0)
            ++bad.layers;
        if (field == 1)
            ++bad.capacity;
        if (field == 2)
            ++bad.width;
        rejects<std::invalid_argument>(
            [&] { plan.create_context_with_kv(cpu::make_dense_decoder_kv(bad)); });
    }
    rejects<std::overflow_error>([] { cpu::DecoderKvLayout{2, INT64_MAX, 2}.dense_bytes(); });
    auto memory = std::make_shared<FailNextAllocation>();
    {
        auto store = std::make_unique<ObservedKv>(layout);
        auto* kv = store.get();
        auto ctx = plan.create_context_with_kv(std::move(store), memory, 1);
        rejects<std::invalid_argument>([&] { ctx.append({-1}); });
        require(!kv->begins, "invalid input reserved KV");
        kv->fail_begin = true;
        rejects<std::bad_alloc>([&] { ctx.prefill({ids[0]}); });
        require(!kv->rollbacks && !ctx.length(), "failed begin started transaction");
        kv->fail_begin = false;
        check_row(ctx.prefill({ids[0]}), full, 0);
        cpu::DecodeProfile profile;
        profile.chunks = 42;
        kv->fail_read = true;
        rejects<std::bad_alloc>([&] { ctx.append(Tokens(ids.size() - 1, 0), &profile); });
        kv->fail_read = false;
        memory->armed = true;
        rejects<std::bad_alloc>([&] { ctx.decode(0, &profile); });
        require(profile.chunks == 42 && ctx.length() == 1 && kv->committed == 1 &&
                    kv->rollbacks == 2 && kv->commits == 1,
                "failed append published KV");
        const float dummy = 0.f;
        cpu::DecoderKvSegment short_span{&dummy, &dummy, 1};
        kv->injected = {&short_span, 1};
        rejects<std::logic_error>([&] { ctx.decode(0, &profile); });
        require(kv->rollbacks == 3 && ctx.length() == 1 && profile.chunks == 42,
                "malformed KV segments published history");
        kv->injected = {};
        check_row(ctx.append(Tokens(ids.begin() + 1, ids.end())), full, ids.size() - 1);
        require(kv->commits == 2 && kv->committed == ids.size(), "chunk published separately");
        ctx.reset();
        require(!kv->committed && !ctx.length(), "reset did not release history");
        check_row(ctx.prefill({ids[0]}), full, 0);
    }
    require(!memory->live, "injected KV context leaked scratch");
}

void check_model(const char* name) {
    const auto base = std::filesystem::path(TINYINFER_TEST_SOURCE_DIR) / "fixtures" / name;
    const auto model = onnx::OnnxImporter{}.load(base.string() + ".onnx");
    const auto& shape = model.graph().value(model.input_id("tokens")).spec.shape;
    std::ifstream golden(base.string() + ".golden");
    cpu::DecoderPlan plan(model.graph());
    std::vector<Tokens> samples;
    for (int sample = 0; sample < 3; ++sample) {
        Tokens ids(shape[0]);
        for (auto& id : ids) {
            if (!(golden >> id) || id < 0 || id >= shape[1])
                throw std::runtime_error("bad golden token");
        }
        const auto full = full_logits(model, ids, &golden);
        splits(plan, ids, full);
        samples.push_back(std::move(ids));
    }
    std::string extra;
    require(!(golden >> extra), "trailing golden data");
    batch_protocol(plan, samples.front());
    storage_protocol(plan, samples.front(), full_logits(model, samples.front()));
    retry_and_isolation(model, plan, samples.front(), samples.back());
    const auto counter = std::make_shared<FailNextAllocation>();
    {
        auto sequence = plan.create_context(counter);
        const auto resident = counter->live;
        const auto calls = counter->calls;
        for (const auto& ids : samples) {
            sequence.reset();
            sequence.prefill({ids.begin(), ids.end() - 1});
            sequence.decode(ids.back());
            require(counter->live == resident, "temporary storage retained");
        }
        require(counter->calls == calls + 2 * samples.size(), "expected only logits allocations");
    }
    require(counter->live == 0, "decoder storage leaked");
    auto survivor = cpu::DecoderPlan(model.graph()).create_context();
    check_row(survivor.prefill({samples[0][0], samples[0][1]}), full_logits(model, samples[0]), 1);

    // A checkpoint with individually valid matrices but inconsistent FFN widths.
    Graph bad_weights;
    for (const auto& v : model.graph().values()) {
        if (!model.graph().is_constant(v.id))
            continue;
        if (v.name == "down_weight") {
            auto bad_shape = v.spec.shape;
            ++bad_shape[0];
            bad_weights.add_constant(v.name, Tensor(bad_shape));
        } else {
            bad_weights.add_constant(v.name, model.graph().constant(v.id));
        }
    }
    rejects<std::invalid_argument>([&] { cpu::DecoderPlan invalid(bad_weights); });
}
// Independent full-sequence reference: materialize the causal matrix per head
// and finish every position of a layer before advancing to the next layer.
void stacked(cpu::DecoderConfig config, int h = 6, bool llama = false) {
    const int f = h == 72 ? 75 : 11;
    constexpr int v = 7, c = 5;
    const auto d = h / config.heads;
    const auto kv_heads = config.kv_heads.value_or(config.heads);
    const auto kv_width = kv_heads * d;
    Graph graph;
    std::unordered_map<std::string, Tensor> weights;
    std::mt19937 rng(37);
    auto add = [&](const std::string& name, Shape shape) {
        Tensor t(shape);
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.at(i) = (shape.size() == 1 ? 1.f : 0.f) + (int(rng() % 17) - 8) / 16.f;
        graph.add_constant(name, t);
        weights.emplace(name, std::move(t));
    };
    add("embedding", {v, h});
    if (!llama)
        add("position", {c, h});
    add("final_norm_scale", {h});
    add("lm_head", {h, v});
    for (int i = 0; i < config.layers; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        add(p + "attention_norm_scale", {h});
        add(p + "ffn_norm_scale", {h});
        for (auto name : {"query", "out"})
            add(p + name + "_weight", {h, h});
        for (auto name : {"key", "value"})
            add(p + name + "_weight", {h, kv_width});
        if (llama)
            add(p + "gate_weight", {h, f});
        add(p + "up_weight", {h, f});
        add(p + "down_weight", {f, h});
    }

    const Tokens ids{1, 6, 3, 0, 2};
    Tensor tokens({c, v});
    for (int t = 0; t < c; ++t)
        tokens.at({t, ids[t]}) = 1;
    auto x = ops::matmul(tokens, weights.at("embedding"));
    if (!llama)
        x = ops::add(x, weights.at("position"));
    const cpu::LlamaOptions options{c, 0.002f, 100.f};
    auto normalize = [&](const Tensor& input, const Tensor& scale) {
        if (!llama)
            return ops::layer_norm(input, scale);
        Tensor result({c, h});
        for (int t = 0; t < c; ++t) {
            double sum = 0;
            for (int a = 0; a < h; ++a)
                sum += std::pow(input.at({t, a}), 2);
            for (int a = 0; a < h; ++a)
                result.at({t, a}) = static_cast<float>(input.at({t, a}) * scale.at(a) /
                                                       std::sqrt(sum / h + options.rms_epsilon));
        }
        return result;
    };
    // Only the oracle materializes repeated heads, using full-sequence projections.
    auto expand = [&](const Tensor& compact) {
        Tensor result({c, h});
        for (int t = 0; t < c; ++t)
            for (int col = 0; col < h; ++col) {
                const auto source = (col / d) * kv_heads / config.heads;
                result.at({t, col}) = compact.at({t, source * d + col % d});
            }
        return result;
    };
    for (int i = 0; i < config.layers; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        auto norm = normalize(x, weights.at(p + "attention_norm_scale"));
        auto q = ops::matmul(norm, weights.at(p + "query_weight"));
        auto k = expand(ops::matmul(norm, weights.at(p + "key_weight")));
        auto value = expand(ops::matmul(norm, weights.at(p + "value_weight")));
        Tensor mixed({c, h});
        for (int head = 0; head < config.heads; ++head) {
            Tensor scores({c, c});
            for (int t = 0; t < c; ++t) {
                for (int j = 0; j < c; ++j) {
                    float dot = 0;
                    if (llama) {
                        // Relative rotation R(j-t) on K, independent of the cached absolute
                        // rotations.
                        for (auto a = 0; a < d / 2; ++a) {
                            const auto lo = head * d + a, hi = lo + d / 2;
                            const double angle =
                                (j - t) / std::pow(options.rope_theta, 2.0 * a / d);
                            const double cs = std::cos(angle), sn = std::sin(angle);
                            const double u = k.at({j, lo}), vj = k.at({j, hi});
                            dot += static_cast<float>(q.at({t, lo}) * (u * cs - vj * sn) +
                                                      q.at({t, hi}) * (u * sn + vj * cs));
                        }
                    } else {
                        for (auto a = head * d; a < (head + 1) * d; ++a)
                            dot += q.at({t, a}) * k.at({j, a});
                    }
                    scores.at({t, j}) = j > t ? -1e9f : dot / std::sqrt(float(d));
                }
            }
            auto probs = ops::softmax(scores);
            for (int t = 0; t < c; ++t)
                for (auto a = head * d; a < (head + 1) * d; ++a)
                    for (int j = 0; j <= t; ++j)
                        mixed.at({t, a}) += probs.at({t, j}) * value.at({j, a});
        }
        auto residual = ops::add(x, ops::matmul(mixed, weights.at(p + "out_weight")));
        auto ff = normalize(residual, weights.at(p + "ffn_norm_scale"));
        auto up = ops::matmul(ff, weights.at(p + "up_weight"));
        if (llama) {
            const auto gate = ops::matmul(ff, weights.at(p + "gate_weight"));
            for (std::size_t j = 0; j < up.numel(); ++j) {
                const double g = gate.at(j);
                up.at(j) *= static_cast<float>(g / (1 + std::exp(-g)));
            }
        } else {
            up = ops::relu(up);
        }
        x = ops::add(residual, ops::matmul(up, weights.at(p + "down_weight")));
    }
    auto full = ops::matmul(normalize(x, weights.at("final_norm_scale")), weights.at("lm_head"));
    auto make_plan = [&](cpu::DecoderConfig cfg) {
        return llama ? cpu::DecoderPlan::llama(graph, cfg, options) : cpu::DecoderPlan(graph, cfg);
    };
    auto plan = make_plan(config);
    if (llama) {
        auto panel_options = options;
        panel_options.layout = cpu::WeightLayout::Panel64;
        auto panels = cpu::DecoderPlan::llama(graph, config, panel_options);
        require(panels.packed_weight_bytes() == plan.packed_weight_bytes(), "plan packing bytes");
        if (h == 64 || h == 72) {
            auto fp = panels.create_context();
            rejects<std::invalid_argument>([&] { fp.enable_w8a8(); });
            rejects<std::invalid_argument>([&] { panels.preinterleave_w8a8(); });
            auto quant = panel_options;
            quant.layout = cpu::WeightLayout::Int8Panel64;
            for (std::size_t group : {32, 64, 128}) {
                for (bool fp_head : {false, true}) {
                    quant.int8 = {group, fp_head};
                    auto mixed = cpu::DecoderPlan::llama(graph, config, quant);
                    auto bytes = [group](std::size_t k, std::size_t n) {
                        return n * (k + ((k + group - 1) / group) * sizeof(float));
                    };
                    const auto layer =
                        2 * bytes(h, h) + 2 * bytes(h, kv_width) + 2 * bytes(h, f) + bytes(f, h);
                    const auto head = fp_head ? h * v * sizeof(float) : bytes(h, v);
                    require(mixed.packed_weight_bytes() == config.layers * layer + head,
                            "group or head setting lost in decoder plan");
                    auto ctx = mixed.create_context();
                    rejects<std::logic_error>([&] { mixed.preinterleave_w8a8(); });
                    require(!mixed.preinterleaved(), "live plan was modified");
                    auto prepared = cpu::DecoderPlan::llama(graph, config, quant);
                    {
                        auto alias = prepared;
                        rejects<std::logic_error>([&] { prepared.preinterleave_w8a8(); });
                        require(!alias.preinterleaved(), "shared plan was modified");
                    }
                    prepared.preinterleave_w8a8();
                    if (!fp_head)
                        batch_protocol(prepared, ids, true);
                    auto fast = prepared.create_context(default_allocator(), 2);
                    fast.set_thread_pool(std::make_shared<cpu::ThreadPool>(
                        3,
                        cpu::ThreadPolicy::Hybrid,
                        cpu::CoreAffinity::Unbound,
                        12,
                        h == 72 ? cpu::SpinPolicy::Adaptive : cpu::SpinPolicy::Fixed));
                    fast.set_decode_teams({3, 1, 1, 2, 3, 2, 3, 16});
                    prepared.preinterleave_w8a8();
                    require(prepared.preinterleaved() &&
                                fast.w8a8_kernel() == cpu::default_w8a8_kernel() &&
                                prepared.packed_weight_bytes() == mixed.packed_weight_bytes(),
                            "prepared plan");
                    rejects<std::logic_error>([&] { fast.enable_w8a8(false); });
                    auto first = ctx.prefill(ids);
                    ctx.reset();
                    auto replay = ctx.prefill(ids);
                    require(!std::memcmp(first.data(), replay.data(), first.size_bytes()),
                            "mixed precision prefill changed after reset");
                    auto allocator = std::make_shared<FailNextAllocation>();
                    auto dynamic = mixed.create_context(allocator, 2);
                    const auto before = allocator->live;
                    allocator->armed = true;
                    rejects<std::bad_alloc>([&] { dynamic.enable_w8a8(); });
                    require(!dynamic.w8a8_workspace_bytes(), "failed activation setup published");
                    dynamic.enable_w8a8();
                    require(dynamic.w8a8_kernel() == cpu::default_w8a8_kernel(),
                            "wrong context kernel");
                    rejects<std::invalid_argument>(
                        [&] { dynamic.enable_w8a8(true, static_cast<cpu::W8A8Kernel>(99)); });
                    require(dynamic.w8a8_kernel() == cpu::default_w8a8_kernel(),
                            "failed switch lost workspace");
                    const auto scratch = dynamic.w8a8_workspace_bytes();
                    require(scratch && allocator->live == before + scratch,
                            "activation storage accounting");
                    auto calls = allocator->calls;
                    auto chunked = dynamic.prefill(ids);
                    fast.enable_joint_decode();
                    cpu::DecodeProfile profile;
                    auto optimized = fast.prefill(ids, &profile);
                    require(!profile.joint_groups, "joint dispatch changed prefill");
                    require(!std::memcmp(optimized.data(), chunked.data(), chunked.size_bytes()),
                            "preinterleaved chunked prefill mismatch");
                    fast.reset();
                    fast.prefill({ids.front()});
                    auto oracle = mixed.create_context();
                    oracle.enable_w8a8(true, cpu::W8A8Kernel::Scalar);
                    auto expected = oracle.prefill(ids);
                    require(!std::memcmp(expected.data(), chunked.data(), expected.size_bytes()),
                            "SIMD prefill differs from scalar");
                    oracle.reset();
                    oracle.prefill({ids.front()});
                    rejects<std::logic_error>([&] { dynamic.enable_w8a8(false); });
                    require(allocator->calls == calls + 1,
                            "prefill allocated extra activation scratch");
                    dynamic.reset();
                    dynamic.prefill({ids.front()});
                    allocator->armed = true;
                    rejects<std::bad_alloc>([&] { dynamic.decode(ids[1]); });
                    require(dynamic.length() == 1, "failed W8A8 decode committed");
                    calls = allocator->calls;
                    for (std::size_t i = 1; i < ids.size(); ++i) {
                        auto logits = dynamic.decode(ids[i]);
                        auto scalar = oracle.decode(ids[i]);
                        fast.enable_joint_decode(i != 2);
                        auto k4 = fast.decode(ids[i], &profile);
                        require(profile.joint_groups == (i == 2 ? 0 : 2 * config.layers),
                                "unexpected joint decode group count");
                        require(profile.joint_qkv_ns <= profile.qkv_ns &&
                                    profile.joint_up_gate_ns <= profile.up_gate_ns,
                                "joint timer outside projection stage");
                        if (i == 2)
                            require(!profile.joint_qkv_ns && !profile.joint_up_gate_ns,
                                    "non-joint projection recorded joint time");
                        require(!std::memcmp(logits.data(), k4.data(), k4.size_bytes()),
                                "K4 decode mismatch");
                        require(!std::memcmp(logits.data(), scalar.data(), scalar.size_bytes()),
                                "SIMD decode differs from scalar");
                        if (i + 1 == ids.size())
                            require(
                                !std::memcmp(logits.data(), chunked.data(), chunked.size_bytes()),
                                "W8A8 chunk or retry mismatch");
                    }
                    require(allocator->calls == calls + ids.size() - 1,
                            "decode scratch not reused");
                    dynamic.reset();
                    dynamic.enable_w8a8(false);
                    require(!dynamic.w8a8_kernel().has_value(), "kernel still selected");
                    require(!dynamic.w8a8_workspace_bytes(), "W8A8 scratch retained after disable");
                }
            }
        }
        auto row_ctx = plan.create_context();
        auto panel_ctx = panels.create_context();
        for (int t = 0; t < c; ++t) {
            auto a = t ? row_ctx.decode(ids[t]) : row_ctx.prefill({ids[0]});
            auto b = t ? panel_ctx.decode(ids[t]) : panel_ctx.prefill({ids[0]});
            require(!std::memcmp(a.data(), b.data(), a.size_bytes()),
                    "decoder panel logits mismatch");
        }
        for (auto bad : {cpu::LlamaOptions{0}, {c, 0.f}, {c, 1e-5f, 1.f}})
            rejects<std::invalid_argument>([&] { cpu::DecoderPlan::llama(graph, config, bad); });
        rejects<std::invalid_argument>([&] { make_plan({h, config.layers}); });
    } else if (d % 2 == 0) {
        rejects<std::invalid_argument>([&] { cpu::DecoderPlan::llama(graph, config, options); });
    }
    for (int chunk : {1, 2, 3, 4, 5, 32})
        splits(plan, ids, full, config.layers, chunk);
    rejects<std::invalid_argument>([&] { plan.create_context(default_allocator(), 0); });
    rejects<std::invalid_argument>([&] { plan.create_context(default_allocator(), -1); });
    auto alloc = std::make_shared<FailNextAllocation>();
    auto ctx = plan.create_context(alloc, 2);
    const auto scratch = (2 * (4 * h + 2 * f) + 2 * c) * sizeof(float);
    const auto kv = 2 * config.layers * c * kv_width * sizeof(float);
    require(alloc->live == scratch + kv, "unexpected resident KV or workspace size");
    const auto initial_calls = alloc->calls;
    auto other = plan.create_context();
    other.prefill({4, 5});
    cpu::DecodeProfile profile;
    profile.chunks = 99;
    alloc->armed = true;
    rejects<std::bad_alloc>([&] { ctx.prefill({4, 5, 6}, &profile); });
    require(profile.chunks == 99, "failed prefill published a partial profile");
    require(ctx.length() == 0 &&
                ctx.projected_rows() == 3 * static_cast<std::size_t>(config.layers),
            "failed multi-chunk prefill did not stage all rows atomically");
    auto first = ctx.prefill({ids[0]});
    alloc->armed = true;
    rejects<std::bad_alloc>([&] { ctx.decode(0, &profile); });
    require(profile.chunks == 99, "failed decode published a partial profile");
    require(ctx.length() == 1, "failed stacked decode committed");
    other.decode(1);
    for (int t = 1; t < c; ++t) {
        check_row(ctx.decode(ids[t], &profile), full, t);
        require(profile.chunks == 1 &&
                    profile.layer_batches == static_cast<std::size_t>(config.layers),
                "decode profile must be per call");
    }
    ctx.reset();
    check_row(ctx.prefill(ids, &profile), full, c - 1);
    require(profile.chunks == 3 &&
                profile.layer_batches == 3 * static_cast<std::size_t>(config.layers),
            "missing tail chunk in profile");
    require(profile.softmax_ns <= profile.attention_ns, "softmax outside attention");
    if (!llama)
        require(profile.rope_ns == 0, "unexpected RoPE measurement");
    check_row(first, full, 0);
    require(alloc->calls == initial_calls + c + 1, "unexpected per-token allocations");
    require(alloc->live == scratch + kv + v * sizeof(float), "unexpected retained storage");
    // A failed multi-chunk continuation can leave physical rows past
    // length(), but must never expose them to a shorter, different retry.
    ctx.reset();
    using cpu::AppendMode;
    rejects<std::logic_error>([&] { ctx.append({1}, AppendMode::Decode); });
    rejects<std::invalid_argument>([&] { ctx.append({}); });
    check_row(ctx.append({ids[0]}), full, 0);
    const auto before = ctx.projected_rows();
    profile.chunks = 77;
    rejects<std::invalid_argument>([&] { ctx.append({1, 2}, AppendMode::Decode); });
    rejects<std::invalid_argument>([&] { ctx.append({2, 3, -1}, &profile); });
    rejects<std::length_error>([&] { ctx.append(ids, &profile); });
    require(ctx.length() == 1 && ctx.projected_rows() == before && profile.chunks == 77,
            "append validation touched committed state");
    alloc->armed = true;
    rejects<std::bad_alloc>([&] { ctx.append({2, 4, 5}, &profile); });
    require(ctx.length() == 1 && ctx.projected_rows() == before + 3 * config.layers &&
                profile.chunks == 77,
            "failed continuation committed a chunk or profile");
    check_row(ctx.append({ids[1], ids[2]}, &profile), full, 2);
    require(profile.chunks == 1 && ctx.length() == 3, "append retry did not commit");
    check_row(ctx.append({ids[3]}, AppendMode::Prefill), full, 3);
    check_row(ctx.append({ids[4]}, AppendMode::Decode), full, 4);
    rejects<std::length_error>([&] { ctx.append({0}); });
    ctx.reset();
    ctx.append({ids[0], ids[1]});
    check_row(ctx.append({ids[2], ids[3], ids[4]}, &profile), full, 4);
    require(profile.chunks == 2 && ctx.length() == 5, "lost incremental tail chunk");
    check_row(first, full, 0);
    if (config.heads > 1) {
        const auto wrong_width = kv_heads == 1 ? config.heads : 1;
        rejects<std::invalid_argument>(
            [&] { make_plan({config.heads, config.layers, wrong_width}); });
    }
    for (auto bad : {cpu::DecoderConfig{0, 1},
                     {h + 1, 1},
                     {1, 0},
                     {config.heads, config.layers + 1, kv_heads},
                     {config.heads, config.layers, 0},
                     {config.heads, config.layers, -1},
                     {config.heads, config.layers, config.heads + 1}})
        rejects<std::invalid_argument>([&] { make_plan(bad); });
}
} // namespace

void gemv_shapes() {
    for (int n : {1, 7, 8, 13, 32, 576, 1536, 4099, 49152}) {
        Tensor input({1, 70}), weight({35, n}), buffer({2, n});
        for (std::size_t i = 0; i < input.numel(); ++i)
            input.at(i) = (int(i % 7) - 3) / 8.f;
        for (std::size_t i = 0; i < weight.numel(); ++i)
            weight.at(i) = (int(i % 17) - 8) / 16.f;
        auto x = input.slice(1, 0, 70, 2);
        auto y = buffer.narrow(0, 1, 1);
        cpu::PackedMatMulRhs packed(weight);
        Tensor reference({1, n});
        cpu::matmul_strided(x, weight, reference);
        for (int pass = 0; pass < 2; ++pass) {
            cpu::gemv_packed_simd(x, packed, y);
            for (int i = 0; i < n; ++i)
                require(y.at(i) == reference.at(i), "GEMV mismatch");
        }
        rejects<std::invalid_argument>(
            [&] { cpu::gemv_packed_simd(Tensor({2, 35}), packed, buffer); });
    }
    Tensor empty({1, 0}), output({1, 9});
    output.at(0) = 5;
    cpu::gemv_packed_simd(empty, cpu::PackedMatMulRhs(Tensor({0, 9})), output);
    require(output.at(0) == 0, "zero K did not clear output");
}

void prefill_shapes() {
    for (int m : {1, 2, 3, 4, 5, 6, 15, 32}) {
        for (int n : {7, 16, 31, 64, 80}) {
            constexpr int k = 131;
            Tensor input({m, k * 2}), weight({k, n}), buffer({m + 2, n}), reference({m, n});
            for (std::size_t i = 0; i < input.numel(); ++i)
                input.at(i) = (int(i % 19) - 9) / 8.f;
            for (std::size_t i = 0; i < weight.numel(); ++i)
                weight.at(i) = (int(i % 23) - 11) / 16.f;
            cpu::PackedMatMulRhs packed(weight);
            auto y = buffer.narrow(0, 1, m);
            buffer.at(n - 1) = buffer.at((m + 1) * n) = 42.f;
            for (int step : {2, 1}) {
                auto x = input.slice(1, 0, k * step, step);
                cpu::matmul_strided(x, weight, reference);
                cpu::prefill_packed_simd(x, packed, y);
                for (std::size_t i = 0; i < y.numel(); ++i)
                    require(y.at(i) == reference.at(i), "prefill GEMM mismatch");
                require(buffer.at(n - 1) == 42.f && buffer.at((m + 1) * n) == 42.f,
                        "prefill GEMM overwrote adjacent rows");
            }
        }
    }
    Tensor empty({4, 0}), output({4, 16});
    cpu::PackedMatMulRhs packed(Tensor({0, 16}));
    output.at(63) = 5;
    cpu::prefill_packed_simd(empty, packed, output);
    require(output.at(63) == 0, "zero K did not clear prefill output");
    rejects<std::invalid_argument>(
        [&] { cpu::prefill_packed_simd(Tensor({4, 1}), packed, output); });
}

void short_prefill_shapes() {
    for (int n : {496, 512, 576, 1536, 1552}) {
        for (int k : {15, 16, 17, 67}) {
            Tensor weight({k, n}), input({5, k}), buffer({5, n}), reference({5, n});
            for (std::size_t i = 0; i < weight.numel(); ++i)
                weight.data<float>()[i] = (int(i % 29) - 14) / 17.f;
            for (std::size_t i = 0; i < input.numel(); ++i)
                input.data<float>()[i] = (int(i % 11) - 5) / 7.f;
            cpu::PackedMatMulRhs packed(weight);
            for (int m : {2, 3, 4, 5}) {
                auto x = input.narrow(0, 0, m);
                auto y = buffer.narrow(0, 5 - m, m);
                auto old = reference.narrow(0, 0, m);
                cpu::prefill_packed_simd(x, packed, old, false);
                cpu::prefill_packed_simd(x, packed, y);
                for (std::size_t i = 0; i < y.numel(); ++i)
                    require(y.data<float>()[i] == old.data<float>()[i], "short prefill mismatch");
            }
        }
    }
}

void thread_pool_contract(cpu::ThreadPolicy policy,
                          unsigned spin_us = 0,
                          cpu::SpinPolicy wait = cpu::SpinPolicy::Fixed) {
    rejects<std::invalid_argument>([] { cpu::ThreadPool pool(0); });
    cpu::ThreadPool pool(4, policy, cpu::CoreAffinity::Unbound, spin_us, wait);
    require(pool.size() == 4, "pool size excludes caller");
    pool.parallel_for(0, [](auto, auto) { throw std::runtime_error("empty range ran"); });
    const auto caller = std::this_thread::get_id();
    std::thread::id worker;
    pool.parallel_for(4, [&](auto begin, auto) {
        if (begin == 1)
            worker = std::this_thread::get_id();
    });
    require(worker != caller && worker != std::thread::id{}, "no worker dispatched");
    for (int fail : {0, 1}) {
        std::atomic<int> finished{0};
        rejects<std::runtime_error>([&] {
            pool.parallel_for(4, [&](auto begin, auto) {
                if (begin == static_cast<std::size_t>(fail))
                    throw std::runtime_error("task failed");
                ++finished;
            });
        });
        require(finished == 3, "exception escaped before barrier");
    }
    std::atomic<int> total{0};
    auto submit = [&] {
        for (int i = 1; i <= 32; ++i)
            pool.parallel_for(
                i,
                [&](auto first, auto last) {
                    pool.parallel_for(last - first, [&](auto a, auto b) { total += int(b - a); });
                },
                i % 5);
    };
    std::thread second(submit);
    submit();
    second.join();
    require(total == 32 * 33, "concurrent or nested work lost");
    pool.parallel_for(4, [&](auto begin, auto) {
        if (begin == 1)
            require(worker == std::this_thread::get_id(), "worker was recreated");
    });
}

void spin_budget() {
    cpu::detail::DispatchPressure pressure;
    pressure.observe(1000000);
    require(!pressure.high, "single outlier triggered backoff");
    for (int i = 0; i < 8; ++i)
        pressure.observe(150);
    require(pressure.high && pressure.lanes(4, 2048, true) == 2, "missing load backoff");
    for (int i = 0; i < 32; ++i)
        pressure.observe(1);
    require(!pressure.high && pressure.lanes(4, 2048, false) == 4 &&
                pressure.lanes(4, 256, false) == 1,
            "load recovery");
    cpu::ThreadPool pool(
        4, cpu::ThreadPolicy::Fixed, cpu::CoreAffinity::Unbound, 8, cpu::SpinPolicy::LoadAware);
    require(pool.load_aware() && pool.attention_threads(4, 512) == 1, "short attention");
    for (int i = 0; i < 2; ++i) {
        pool.begin_dispatch_profile();
        pool.parallel_for(4, [](auto, auto) {});
        auto sample = pool.end_dispatch_profile();
        require(sample.submissions == 1 && sample.migrations == 0 && sample.worker_budget_us <= 24,
                "load profile reset or cap");
#if defined(_WIN32) || defined(__linux__)
        require(sample.cpu_samples == 4, "missing participant CPUs");
#endif
        pool.parallel_for(3, [](auto, auto) {});
    }
    cpu::detail::SpinHistory history;
    require(!history.budget(0, 4, 0) && !history.budget(40, 1, 0), "zero or serial spin");
    const auto hot = history.budget(40, 4, 0);
    require(hot && hot <= 40 && history.budget(40, 16, 0) < hot, "team scaling");
    require(history.budget(40, 16, 1, true) == 40 && history.budget(40, 16, 40, true) < 40,
            "dense large team recovery");
    require(history.budget(40, 4, 40) < hot && !history.budget(40, 4, 160), "idle backoff");
    for (int i = 0; i < 10; ++i)
        history.observe(UINT64_MAX, 40);
    const auto cold = history.budget(40, 4, 0);
    require(cold < hot && history.budget(40, 16, 1, true) < 40, "long waits did not reduce budget");
    for (int i = 0; i < 32; ++i)
        history.observe(2, 40);
    require(history.budget(40, 4, 0) > cold, "spin budget failed to recover");
    for (int i = 0; i < 32; ++i)
        history.observe(UINT64_MAX, UINT_MAX);
    require(history.budget(UINT_MAX, 4, 0) <= UINT_MAX / 2, "large cap overflow");

    for (auto policy : {cpu::SpinPolicy::Fixed, cpu::SpinPolicy::Adaptive}) {
        cpu::ThreadPool pool(4, cpu::ThreadPolicy::Hybrid, cpu::CoreAffinity::Unbound, 40, policy);
        pool.parallel_for(4, [](auto, auto) {});
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        pool.begin_dispatch_profile();
        pool.parallel_for(4, [](auto, auto) {});
        const auto stats = pool.end_dispatch_profile();
        require(stats.worker_tasks == 3 &&
                    stats.worker_budget_us == (policy == cpu::SpinPolicy::Fixed ? 120 : 0),
                "idle budget accounting");
    }
}

void spin_transitions(cpu::SpinPolicy policy) {
    cpu::ThreadPool pool(9, cpu::ThreadPolicy::Hybrid, cpu::CoreAffinity::Unbound, 12, policy);
    pool.begin_dispatch_profile(3);
    for (int cycle = 0; cycle < 100; ++cycle) {
        if (cycle % 20 == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        for (std::size_t team : {9, 1, 2, 8, 5, 4, 9}) {
            std::atomic<int> counts[19]{};
            std::atomic<std::size_t> participants{0};
            pool.parallel_for(
                19,
                [&](auto first, auto last) {
                    ++participants;
                    for (auto j = first; j < last; ++j)
                        ++counts[j];
                },
                team);
            require(participants == team, "wrong spin team size");
            for (auto& hits : counts)
                require(hits == 1, "lost or repeated spin task");
        }
    }
    std::vector<cpu::ThreadPool::DispatchSample> trace;
    const auto profile = pool.end_dispatch_profile(&trace);
    require(profile.submissions == 600, "wrong dispatch count");
    require(trace.size() == 3 && trace[0].team == 9 && trace[1].team == 2 && trace[2].team == 8,
            "trace order, serial filtering or cap");
    require(trace[0].last_worker_ns + trace[1].last_worker_ns + trace[2].last_worker_ns <=
                profile.last_worker_ns,
            "trace exceeds total");
    pool.begin_dispatch_profile();
    require(!pool.end_dispatch_profile(&trace).submissions && trace.empty(),
            "dispatch profile not cleared");
}

void projection_scheduler() {
    using Scheduler = cpu::ProjectionScheduler;
    rejects<std::invalid_argument>([] { Scheduler bad(nullptr); });
    Scheduler one(std::make_shared<cpu::ThreadPool>(1));
    require(one.calibration().samples.empty() && one.team(128 * 1024 * 1024, 128) == 1,
            "single-thread calibration");
    const Scheduler::Calibration low{
        0.1, {{2, 1000}, {4, 3000}, {8, 5000}}, 0, Scheduler::Policy::GapOnly};
    const Scheduler::Calibration high{0.1, {{2, 50000}, {4, 60000}, {8, 70000}}};
    require(Scheduler::select(low, 0, 16) == 1 && Scheduler::select(low, 200 * 1024, 16) == 1 &&
                Scheduler::select(low, 400 * 1024, 16) == 2 &&
                Scheduler::select(high, 400 * 1024, 16) == 1 &&
                Scheduler::select(high, 16 * 1024 * 1024, 16) == 8 &&
                Scheduler::select(low, 16 * 1024 * 1024, 3) == 2,
            "size, dispatch or tile cap");
    require(Scheduler::busiest(9, 8) == 2. / 9 && Scheduler::busiest(9, 4) == 3. / 9 &&
                Scheduler::busiest(48, 8) == 1. / 8 && Scheduler::busiest(0, 0) == 1.,
            "unbalanced final wave");
    Scheduler::Calibration measured{
        0.1, {{2, 1000, 0, 0, 600, 700}, {4, 1200, 0, 0, 450, 500}}, 1000};
    require(Scheduler::select(measured, 600000, 9) == 4 &&
                Scheduler::select(measured, 600000, 9, 2) == 2,
            "measured gain and joint cap");
    // A fourth thread leaves three tiles on the busiest worker for nine
    // output tiles. Nine and twelve tiles therefore have different gains.
    measured.samples[1].gemv_upper_ns = 660;
    require(Scheduler::select(measured, 600000, 9) == 2 &&
                Scheduler::select(measured, 600000, 12) == 4,
            "tail imbalance ignored");
    measured.samples[1].gemv_upper_ns = 990;
    require(Scheduler::select(measured, 600000, 9) == 2, "noisy larger team");
    measured.samples[0].gemv_upper_ns = 0;
    require(Scheduler::select(measured, 600000, 9) == 1, "missing probe should stay serial");
    Scheduler odd(std::make_shared<cpu::ThreadPool>(3));
    require(odd.calibration().policy == Scheduler::Policy::Measured, "default scheduler changed");
    require(odd.calibration().samples.size() == 2 && odd.calibration().samples.back().team == 3 &&
                odd.calibration().ns_per_byte > 0,
            "non-power-of-two pool");
    for (const auto& sample : odd.calibration().samples)
        require(sample.gemv_ns > 0 && sample.gemv_upper_ns >= sample.gemv_ns,
                "missing parallel GEMV sample");
    Scheduler disabled(odd.pool(), Scheduler::Policy::Stable, std::chrono::microseconds(0));
    require(disabled.calibration().expired && disabled.calibration().samples.empty() &&
                disabled.team(32000000, 768) == 1,
            "zero budget must stay serial");
    Scheduler stable(odd.pool(), Scheduler::Policy::Stable, std::chrono::seconds(5));
    const auto& c = stable.calibration();
    require(!c.expired && c.square.tiles == 9 && c.down.tiles == 9 && c.qkv.tiles == 15 &&
                c.gate_up.tiles == 48,
            "missing calibration shape");
    for (const auto* p : {&c.square, &c.qkv, &c.down, &c.gate_up})
        require(p->serial_ns > 0 && !p->timings.empty() && p->timings.front().team == 2 &&
                    p->timings.back().team <= 3,
                "invalid calibration team");
    Scheduler::Calibration risk{};
    risk.policy = Scheduler::Policy::Stable;
    risk.ns_per_byte = 0.1;
    risk.square = {9, 1000, {{2, 0, 0, 0, 500, 550}, {4, 0, 0, 0, 250, 450}}};
    require(Scheduler::select(risk, 280000, 9) == 2 && Scheduler::select(risk, 600000, 9) == 1 &&
                Scheduler::select(risk, 280000, 9, 9, &risk.qkv) == 1,
            "do not substitute square timings for missing deep or joint probes");
    risk.down = risk.square;
    require(Scheduler::select(risk, 600000, 9) == 2, "reject volatile four-thread probe");
    risk.down.timings[1].gemv_upper_ns = 280;
    require(Scheduler::select(risk, 600000, 9) == 4 && Scheduler::select(risk, 600000, 9, 2) == 2,
            "stable gain and thread cap");
    risk.down.timings.front().gemv_upper_ns = 1100;
    require(Scheduler::select(risk, 600000, 9, 2) == 2, "occasional wakeups should not dominate");
    risk.down.timings.front().gemv_upper_ns = 1700;
    require(Scheduler::select(risk, 600000, 9) == 1, "do not jump past a noisy team");
    Scheduler::Decisions decisions{{2, 1, 1, 1, 2, 2, 3, 8}, {4, 4, 4, 1, 4, 4, 3, 8}};
    const cpu::DecodeTeams sizes{300000, 60000, 60000, 200000, 500000, 500000, 500000, 30000000};
    const cpu::DecodeTeams tiles{9, 3, 3, 9, 24, 24, 9, 768};
    auto burst = decisions;
    burst.joint.back() = 16;
    burst.prefer_common_team({0.06, {{8, 20000, 60000, 40000}}}, sizes, tiles);
    require(burst.joint[0] == 4, "expensive common team");
    burst.prefer_common_team({0.06, {{8, 20000, 1000, 39000}}}, sizes, tiles);
    require(burst.joint == cpu::DecodeTeams{8, 8, 8, 8, 8, 8, 8, 16} &&
                burst.separate == decisions.separate,
            "fast common team");
    const cpu::DecodeTeams manual{1, 0, 0, 0, 0, 2, 0, 7};
    require(decisions.resolve({}, true) == decisions.joint &&
                decisions.resolve({}, false) == decisions.separate &&
                decisions.resolve(manual, true) == cpu::DecodeTeams{1, 1, 1, 1, 1, 2, 3, 7} &&
                decisions.resolve(manual, false) == cpu::DecodeTeams{1, 1, 1, 1, 2, 2, 3, 7},
            "manual and joint resolution");
    Scheduler::Decisions base;
    base.joint.fill(1);
    base.separate.fill(1);
    const auto small_batch = base.resolve_batch({}, true, 2, 4, sizes, tiles);
    const auto medium = base.resolve_batch({}, true, 4, 4, sizes, tiles);
    require(medium == base.joint, "premature batch dispatch");
    const auto large = base.resolve_batch({}, true, 16, 4, sizes, tiles);
    require(base.resolve_batch({}, true, 1, 4, sizes, tiles) == base.joint &&
                small_batch == base.joint && large[0] == 4 && large[1] == 4 && large[4] == 4 &&
                large[6] == 3,
            "batch work or tile cap");
    const auto forced = base.resolve_batch(manual, true, 16, 4, sizes, tiles);
    require(forced[0] == 1 && forced[2] == 1 && forced[4] == 1 && forced[5] == 2 && forced[7] == 7,
            "batch overrode manual joint teams");
    const auto separate = base.resolve_batch({}, false, 16, 2, sizes, tiles);
    require(separate[0] == 2 && separate[1] == 1 && separate[7] == 2, "batch worker limit");
}

void adaptive_teams() {
    cpu::ThreadPool pool(16, cpu::ThreadPolicy::Adaptive), fixed(5);
    constexpr std::size_t q = 576 * 576 * sizeof(float);
    constexpr std::size_t up = 576 * 1536 * sizeof(float);
    require(cpu::projection_threads(fixed, 1, q, 18) == 5, "fixed policy changed");
    require(cpu::projection_threads(pool, 32, 512 * 1024 - 1, 12) == 1, "small K/V");
    require(cpu::projection_threads(pool, 1, 512 * 1024, 12) == 1, "small decode");
    require(cpu::projection_threads(pool, 1, q, 18) == 2, "decode Q/O");
    require(cpu::projection_threads(pool, 1, up, 96) == 4, "decode FFN");
    require(cpu::projection_threads(pool, 1, 108 * 1024 * 1024, 3072) == 12, "head");
    require(cpu::projection_threads(pool, 4, up, 96) == 4, "short prompt");
    require(cpu::projection_threads(pool, 32, up, 96) == 16, "full chunk");
    require(cpu::projection_threads(pool, 32, up, 3) == 3, "tile cap");
    for (int limit : {16, 1, 3, 12, 2, 4, 8, 1, 16, 40}) {
        std::atomic<int> calls{0};
        std::atomic<int> visits[37]{};
        pool.parallel_for(
            37,
            [&](auto begin, auto end) {
                ++calls;
                for (auto i = begin; i < end; ++i)
                    ++visits[i];
            },
            limit);
        require(calls == (limit > 16 ? 16 : limit), "team did not resize");
        for (auto& v : visits)
            require(v == 1, "range missed or repeated");
        rejects<std::runtime_error>([&] {
            pool.parallel_for(
                37,
                [](auto, auto end) {
                    if (end == 37)
                        throw std::runtime_error("last range failed");
                },
                limit);
        });
    }
}

void hybrid_teams() {
    using cpu::CoreAffinity;
    using cpu::ThreadPolicy;
    using cpu::ThreadPool;
    ThreadPool pool(16, ThreadPolicy::Hybrid);
    constexpr std::size_t kv = 576 * 192 * sizeof(float);
    require(cpu::projection_threads(pool, 15, kv, 12) == 1, "short KV changed");
    require(cpu::projection_threads(pool, 16, kv, 12) == 6, "long KV stayed serial");
    require(cpu::projection_threads(pool, 32, kv, 3) == 3, "KV exceeded tile count");
    require(cpu::projection_threads(pool, 32, 128 * 1024, 16) == 1, "tiny weights");
    auto p = cpu::core_cpus(CoreAffinity::Performance);
    auto e = cpu::core_cpus(CoreAffinity::Efficiency);
    auto all = cpu::core_cpus(CoreAffinity::PerformanceFirst);
    // On uniform hosts both placement preferences select the same cores.
    if (p != e)
        p.insert(p.end(), e.begin(), e.end());
    require(p == all, "hybrid core order");
    rejects<std::invalid_argument>([&] {
        ThreadPool too_many(all.size() + 1, ThreadPolicy::Hybrid, CoreAffinity::PerformanceFirst);
    });
#ifdef _WIN32
    if (all.empty())
        return;
    auto mask = [] {
        GROUP_AFFINITY group{};
        require(GetThreadGroupAffinity(GetCurrentThread(), &group) != 0, "read affinity");
        return group.Mask;
    };
    const auto original = mask();
    for (auto affinity :
         {CoreAffinity::Performance, CoreAffinity::Efficiency, CoreAffinity::PerformanceFirst}) {
        const auto cpus = cpu::core_cpus(affinity);
        if (cpus.empty())
            continue;
        ThreadPool pinned(cpus.size(), ThreadPolicy::Hybrid, affinity);
        {
            ThreadPool::CallerBinding outer(&pinned);
            const auto target = KAFFINITY{1} << cpus.front();
            require(mask() == target, "binding did not pin caller");
            pinned.parallel_for(cpus.size(), [](auto, auto) {});
            require(mask() == target, "inner submission removed outer binding");
        }
        require(mask() == original, "scoped binding leaked");
        pinned.parallel_for(cpus.size(), [&](auto id, auto) {
            require(mask() == (KAFFINITY{1} << cpus[id]), "thread on wrong core");
        });
        require(mask() == original, "caller affinity leaked");
        rejects<std::runtime_error>([&] {
            pinned.parallel_for(cpus.size(), [](auto, auto end) {
                if (end == 1)
                    throw std::runtime_error("pinned task failed");
            });
        });
        require(mask() == original, "exception leaked caller affinity");
    }
#endif
}

void parallel_projections() {
    cpu::ThreadPool team(3), single(1), adaptive(6, cpu::ThreadPolicy::Adaptive);
    cpu::ThreadPool hybrid(8, cpu::ThreadPolicy::Hybrid);
    for (int n : {17, 192, 528, 533, 1536, 4113}) {
        const int k = n == 192 ? 576 : (n > 4096 ? 37 : 259);
        Tensor weight({k, n});
        for (std::size_t i = 0; i < weight.numel(); ++i)
            weight.data<float>()[i] = (int(i % 29) - 14) / 17.f;
        cpu::PackedMatMulRhs packed(weight);
        for (int m : {1, 3, 7, 16, 31, 32}) {
            Tensor input({m, k * 2}), reference({m, n}), storage({m + 2, n});
            for (std::size_t i = 0; i < input.numel(); ++i)
                input.data<float>()[i] = (int(i % 11) - 5) / 7.f;
            for (int step : {1, 2}) {
                auto x = input.slice(1, 0, k * step, step);
                auto y = storage.narrow(0, 1, m);
                storage.at(n - 1) = storage.at((m + 1) * n) = 42.f;
                auto run = [&](Tensor& out, cpu::ThreadPool* pool) {
                    if (m == 1)
                        cpu::gemv_packed_simd(x, packed, out, pool);
                    else
                        cpu::prefill_packed_simd(x, packed, out, true, pool);
                };
                run(reference, nullptr);
                for (auto* pool : {&single, &team, &adaptive, &hybrid}) {
                    run(y, pool);
                    require(!std::memcmp(y.data(), reference.data(), y.size_bytes()),
                            "parallel projection changed bits");
                }
                cpu::matmul_packed_simd(x, packed, reference, {3, 37, 19});
                for (auto* pool : {&team, &adaptive, &hybrid}) {
                    cpu::matmul_packed_simd(x, packed, y, {3, 37, 19}, pool);
                    require(!std::memcmp(y.data(), reference.data(), y.size_bytes()),
                            "parallel packed GEMM mismatch");
                }
                require(storage.at(n - 1) == 42.f && storage.at((m + 1) * n) == 42.f,
                        "guard row changed");
            }
        }
    }
}

void panel_weights() {
    using cpu::PackedMatMulRhs;
    using cpu::WeightLayout;
    cpu::ThreadPool pool(5, cpu::ThreadPolicy::Hybrid);
    for (int n : {63, 64, 128, 192, 576, 1536, 1601}) {
        constexpr int k = 263;
        Tensor storage({n, k * 2});
        for (std::size_t i = 0; i < storage.numel(); ++i)
            storage.data<float>()[i] = (int((i * 17 + i / k) % 43) - 21) / 19.f;
        auto w = storage.slice(1, 0, k * 2, 2);
        PackedMatMulRhs old(w, true), panels(w, true, WeightLayout::Panel64);
        require(panels.layout() == (n % 64 ? WeightLayout::RowMajor : WeightLayout::Panel64),
                "unexpected panel fallback");
        require(panels.size_bytes() == old.size_bytes(), "weight storage grew");
        for (int col = 0; col < n; ++col)
            for (int i = 0; i < k; ++i)
                require(panels.column_data(col)[i * panels.row_stride()] == old.data()[i * n + col],
                        "transposed strided packing");
        for (int m : {1, 2, 7, 32}) {
            Tensor input({m, 2 * k}), reference({m, n}), output({m + 2, n});
            for (std::size_t i = 0; i < input.numel(); ++i)
                input.data<float>()[i] = (int(i % 17) - 8) / 21.f;
            auto y = output.narrow(0, 1, m);
            output.at(n - 1) = output.at((m + 1) * n) = 42.f;
            for (int step : {1, 2}) {
                auto x = input.slice(1, 0, k * step, step);
                auto run = [&](const PackedMatMulRhs& weight, Tensor& out, cpu::ThreadPool* team) {
                    if (m == 1)
                        cpu::gemv_packed_simd(x, weight, out, team);
                    else
                        cpu::prefill_packed_simd(x, weight, out, true, team);
                };
                run(old, reference, nullptr);
                run(panels, y, &pool);
                require(!std::memcmp(y.data(), reference.data(), y.size_bytes()),
                        "panel projection changed bits");
                require(output.at(n - 1) == 42 && output.at((m + 1) * n) == 42,
                        "panel output overflow");
            }
            auto x = input.narrow(1, 0, k);
            cpu::GemmEpilogue epilogue(y.shape(), nullptr, 0.5f, 1.f, true);
            cpu::matmul_packed_gemm(x, old, reference, epilogue, {3, 96, 31});
            cpu::matmul_packed_gemm(x, panels, y, epilogue, {3, 96, 31});
            require(!std::memcmp(y.data(), reference.data(), y.size_bytes()),
                    "panel epilogue mismatch");
        }
    }
    Tensor x({1, 0}), y({1, 128});
    y.at(127) = 1;
    cpu::gemv_packed_simd(x, PackedMatMulRhs(Tensor({0, 128}), false, WeightLayout::Panel64), y);
    require(y.at(127) == 0, "empty panel projection");
}

void int8_weights(int group) {
    using cpu::PackedMatMulRhs;
    constexpr auto layout = cpu::WeightLayout::Int8Panel64;
    cpu::ThreadPool pool(5, cpu::ThreadPolicy::Hybrid);
    Tensor special({5, 1});
    special.at(0) = 127.f;
    special.at(1) = -127.f;
    special.at(2) = 0.5f;
    special.at(3) = -0.5f;
    special.at(4) = 0.f;
    PackedMatMulRhs rounded(special, false, layout);
    require(rounded.group_size() == 128, "P10 default group changed");
    for (int bad : {0, 1, 31, 48, 256})
        rejects<std::invalid_argument>(
            [&] { PackedMatMulRhs invalid(special, false, layout, bad); });
    const auto* q = rounded.int8_data();
    require(q[0] == 127 && q[1] == -127 && q[2] == 1 && q[3] == -1 && q[4] == 0,
            "INT8 rounding or signed range");
    for (float invalid :
         {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        special.at(0) = invalid;
        rejects<std::invalid_argument>([&] { PackedMatMulRhs bad(special, false, layout); });
    }
    for (int n : {1, 7, 8, 15, 63, 64, 72, 80, 119, 129, 576}) {
        constexpr int k = 259;
        Tensor storage({n, 2 * k}), dequant({k, n});
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < k; ++r)
                storage.data<float>()[c * 2 * k + 2 * r] =
                    c == 0 ? 0.f : ((r * 29 + c * 17) % 71 - 35) * (1 + r / 128) / 73.f;
        auto w = storage.slice(1, 0, 2 * k, 2);
        PackedMatMulRhs packed(w, true, layout, group);
        require(packed.group_size() == static_cast<std::size_t>(group), "INT8 group not retained");
        const auto groups = (k + group - 1) / group;
        require(packed.size_bytes() == n * (k + groups * sizeof(float)) && !packed.data() &&
                    !packed.column_data(0),
                "INT8 retained FP32 payload or padding");
        // Build an independent dense oracle from the original, transposed source.
        for (int c = 0; c < n; ++c) {
            for (int start = 0; start < k; start += group) {
                const int end = std::min(start + group, k);
                float peak = 0;
                for (int i = start; i < end; ++i)
                    peak = std::max(peak, std::abs(storage.data<float>()[c * 2 * k + 2 * i]));
                const float scale = peak ? peak / 127.f : 1.f;
                require(packed.scales()[start / group * n + c] == scale, "INT8 group scale");
                for (int i = start; i < end; ++i)
                    dequant.data<float>()[i * n + c] =
                        std::round(storage.data<float>()[c * 2 * k + 2 * i] / scale) * scale;
            }
        }
        for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17}) {
            // Exercise each row remainder on a panel with a compact tail.
            if (n != 119 && m != 1 && m != 3 && m != 17)
                continue;
            Tensor input({m, 2 * k}), ref({m, n}), buffer({m + 2, n});
            auto y = buffer.narrow(0, 1, m);
            buffer.at(n - 1) = buffer.at((m + 1) * n) = 42.f;
            for (std::size_t i = 0; i < input.numel(); ++i)
                input.data<float>()[i] = (int(i % 19) - 9) / 16.f;
            for (int step : {1, 2}) {
                auto x = input.slice(1, 0, k * step, step);
                cpu::matmul_strided(x, dequant, ref);
                if (m == 1)
                    cpu::gemv_packed_simd(x, packed, y, &pool);
                else
                    cpu::prefill_packed_simd(x, packed, y, true, &pool);
                if (n == 576) {
                    Tensor serial({m, n});
                    cpu::prefill_packed_simd(x, packed, serial, true, nullptr);
                    require(std::memcmp(y.data(), serial.data(), serial.size_bytes()) == 0,
                            "INT8 parallel result differs");
                }
                for (std::size_t i = 0; i < ref.numel(); ++i)
                    require(std::abs(y.at(i) - ref.at(i)) < 1e-4f, "INT8 dense oracle mismatch");
                cpu::GemmEpilogue epilogue(y.shape(), nullptr, 0.5f, 1.f, true);
                cpu::matmul_packed_gemm(x, packed, y, epilogue);
                for (std::size_t i = 0; i < ref.numel(); ++i)
                    require(std::abs(y.at(i) - std::max(0.f, ref.at(i) * 0.5f)) < 1e-4f,
                            "INT8 epilogue");
                require(buffer.at(n - 1) == 42.f && buffer.at((m + 1) * n) == 42.f,
                        "INT8 guard rows");
            }
        }
    }
    Tensor empty({1, 0}), y({1, 65});
    y.at(64) = 1;
    cpu::gemv_packed_simd(empty, PackedMatMulRhs(Tensor({0, 65}), false, layout), y);
    require(y.at(64) == 0, "INT8 zero depth");
}

void prefill_vnni_tiles() {
    using namespace cpu;
    static_assert(prefill_ffn_tile(128, 576, 1536, 64, true) == W8A8Tile::Rows4);
    static_assert(prefill_ffn_tile(128, 1536, 576, 64, true) == W8A8Tile::Rows5);
    static_assert(prefill_ffn_tile(128, 576, 1536, 64, false) == W8A8Tile::Baseline);
    static_assert(prefill_ffn_tile(256, 576, 1536, 64, true) == W8A8Tile::Baseline);
    static_assert(prefill_ffn_tile(256, 1536, 576, 64, true) == W8A8Tile::Baseline);
    static_assert(prefill_ffn_tile(16, 576, 1536, 64, true) == W8A8Tile::Baseline);
    static_assert(prefill_ffn_tile(128, 576, 1536, 128, true) == W8A8Tile::Baseline);
    ThreadPool pool(4);
    for (int group : {32, 64, 128}) {
        // G64 has a 4-byte final group. Cover both expansion and contraction,
        // including a partial last column panel and nonmultiples of R.
        for (int n : {96, 192}) {
            constexpr int k = 132;
            Tensor x({67, k}), w({k, n});
            for (std::size_t i = 0; i < x.numel(); ++i)
                x.at(i) = i < k       ? 0.f
                          : i < 2 * k ? -127.f
                          : i < 3 * k ? 127.f
                                      : float(int(i * 17 % 255) - 127) / 7.f;
            for (std::size_t i = 0; i < w.numel(); ++i)
                w.at(i) =
                    i % n < 2 ? (i % 2 ? -127.f : 127.f) : float(int(i * 13 % 255) - 127) / 11.f;
            PackedMatMulRhs weights(w, false, WeightLayout::Int8Panel64, group);
            weights.preinterleave_w8a8();
            W8A8Workspace ws(67, k, group);
            for (int rows : {1, 3, 4, 5, 6, 7, 9, 11, 15, 16, 63, 64, 67}) {
                ws.quantize(x.narrow(0, 0, rows));
                Tensor ref({rows, n}), out({rows, n});
                ws.project(weights, ref, nullptr, 1, W8A8Tile::Baseline);
                for (auto tile :
                     {W8A8Tile::Rows4, W8A8Tile::Rows5, W8A8Tile::Rows6, W8A8Tile::Auto}) {
                    std::fill_n(
                        out.data_f32(), out.numel(), std::numeric_limits<float>::quiet_NaN());
                    ws.project(weights, out, &pool, 4, tile);
                    require(!std::memcmp(out.data(), ref.data(), ref.size_bytes()),
                            "W8A8 FFN register tile mismatch");
                }
            }
        }
    }
}

void prefill_projection_teams() {
    using namespace cpu;
    ThreadPool pool(8);
    // Production K/V stays serial, but the explicit sweep can use three tiles.
    require(projection_threads(pool, 128, 576 * 192 * sizeof(float), 3) == 1,
            "K/V baseline policy");
    require(projection_threads(pool, 128, 576 * 576 * sizeof(float), 9) == 8, "Q baseline policy");
    Tensor x({17, 128});
    for (std::size_t i = 0; i < x.numel(); ++i)
        x.at(i) = float(int(i % 31) - 15) / 11.f;
    W8A8Workspace ws(17, 128, 64);
    for (int n : {192, 576, 1536}) {
        Tensor w({128, n});
        for (std::size_t i = 0; i < w.numel(); ++i)
            w.at(i) = float(int(i % 17) - 8) / 9.f;
        PackedMatMulRhs rhs(w, false, WeightLayout::Int8Panel64, 64);
        rhs.preinterleave_w8a8();
        for (int m : {1, 2, 4, 17}) {
            ws.quantize(x.narrow(0, 0, m));
            Tensor expected({m, n}), actual({m, n});
            ws.project(rhs, expected);
            for (int team : {1, 2, 4, 8}) {
                std::fill_n(
                    actual.data_f32(), actual.numel(), std::numeric_limits<float>::quiet_NaN());
                pool.begin_dispatch_profile(1);
                ws.project(rhs, actual, &pool, team);
                std::vector<ThreadPool::DispatchSample> trace;
                pool.end_dispatch_profile(&trace);
                const auto active = std::size_t(std::min(team, n / 64));
                require(active == 1 ? trace.empty()
                                    : trace.size() == 1 && trace.front().team == active,
                        "forced projection team must respect tile count");
                require(!std::memcmp(actual.data(), expected.data(), expected.size_bytes()),
                        "split projection changed logits");
            }
        }
    }
}

void batch_quantization() {
    using namespace cpu;
    ThreadPool pool(4);
    constexpr int rows = 257, width = 523;
    Tensor input({rows, width}), weights({width, 17});
    for (std::size_t i = 0; i < weights.numel(); ++i)
        weights.at(i) = float(int(i % 37) - 18) / 9.f;
    for (int i = 0; i < rows * width; ++i)
        input.at(i) = i < width ? 0.f : (i % 32 == 0 ? 127.f : float(i % 113) - 56.5f);
    for (int group : {32, 64, 128}) {
        PackedMatMulRhs packed(weights, false, WeightLayout::Int8Panel64, group);
        W8A8Workspace baseline(rows, width, group);
        W8A8Workspace batch(rows + 1, width + 128, group);
        Tensor ref({rows, 17}), result({rows, 17});
        baseline.quantize(input);
        baseline.project(packed, ref);
        auto check = [&] {
            batch.quantize(input, &pool);
            batch.project(packed, result);
            require(!std::memcmp(ref.data(), result.data(), ref.size_bytes()),
                    "parallel activation quantization");
        };
        check();
        // A late stripe can fail after other workers have written output.
        // Neither the previous nor the partial matrix may remain projectable.
        for (int col : {0, 7, 15, width - 1}) {
            const auto i = (rows - 1) * width + col;
            const float original = input.at(i);
            input.at(i) = col == 7 ? std::numeric_limits<float>::infinity()
                                   : std::numeric_limits<float>::quiet_NaN();
            rejects<std::invalid_argument>([&] { batch.quantize(input, &pool); });
            rejects<std::logic_error>([&] { batch.project(packed, result); });
            input.at(i) = original;
            check();
        }
    }
}

void integer_dot_kernels() {
    using namespace cpu;
    const auto best = w8a8_kernel_available(W8A8Kernel::AvxVnni) ? W8A8Kernel::AvxVnni
                      : w8a8_kernel_available(W8A8Kernel::Avx2)  ? W8A8Kernel::Avx2
                                                                 : W8A8Kernel::Scalar;
    require(W8A8Workspace(1, 1, 32).kernel() == best, "incorrect automatic dot product dispatch");
    for (auto kernel :
         {W8A8Kernel::Scalar, W8A8Kernel::Avx2, W8A8Kernel::AvxVnni, static_cast<W8A8Kernel>(99)}) {
        if (!w8a8_kernel_available(kernel)) {
            rejects<std::invalid_argument>(
                [&] { W8A8Workspace bad(1, 1, 32, default_allocator(), kernel); });
            continue;
        }
        for (int group : {32, 64, 128}) {
            W8A8Workspace scalar(5, 260, group, default_allocator(), W8A8Kernel::Scalar);
            W8A8Workspace simd(5, 260, group, default_allocator(), kernel);
            require(simd.kernel() == kernel && simd.size_bytes() == scalar.size_bytes(),
                    "forced W8A8 path");
            for (int n : {31, 32, 33, 63, 64, 65, 97, 128}) {
                for (int k : {3, 4, 128, 257, 258, 259}) {
                    Tensor weights({k, n}), x({5, k});
                    auto* w = weights.data<float>();
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < n; ++j)
                            w[i * n + j] = j == 0   ? 127.f
                                           : j == 1 ? -127.f
                                                    : ((i * 37 + j * 59) % 255 - 127) / 19.f;
                        x.at({0, i}) = -127.f;
                        x.at({1, i}) = 127.f;
                        x.at({2, i}) = 0.f;
                        x.at({3, i}) = (i % 2 ? -1.f : 1.f) * (i % 127);
                        const float edges[] = {127.f,
                                               0.5f,
                                               -0.5f,
                                               1.5f,
                                               -1.5f,
                                               std::nextafter(0.5f, 0.f),
                                               -0.f,
                                               -126.5f};
                        x.at({4, i}) = edges[i % 8];
                    }
                    PackedMatMulRhs packed(weights, false, WeightLayout::Int8Panel64, group);
                    auto k4 = packed;
                    const auto* data = k4.int8_data();
                    const auto* scales = k4.scales();
                    k4.preinterleave_w8a8();
                    k4.preinterleave_w8a8();
                    require(data == k4.int8_data() && scales == k4.scales() &&
                                k4.size_bytes() == packed.size_bytes(),
                            "K4 replaced weight storage");
                    for (int m : {1, 2, 3, 4, 5}) {
                        auto rows = x.narrow(0, 0, m);
                        Tensor ref({m, n}), y({m, n});
                        scalar.quantize(rows);
                        simd.quantize(rows);
                        scalar.project(packed, ref);
                        simd.project(packed, y);
                        require(!std::memcmp(ref.data(), y.data(), ref.size_bytes()),
                                "W8A8 dot mismatch");
                        require(y.at(0) == -k * 127 * 127 && y.at(1) == k * 127 * 127,
                                "integer saturation");
                        simd.project(k4, y);
                        require(!std::memcmp(ref.data(), y.data(), ref.size_bytes()),
                                "K4 dot mismatch");
                        rejects<std::invalid_argument>([&] { prefill_packed_simd(rows, k4, y); });
                    }
                }
            }
        }
    }
}

void prefill_dispatch() {
    using namespace cpu;
    static_assert(default_prefill_policy.parallel_attention &&
                  default_prefill_policy.optimize_operators);
    static_assert(default_prefill_policy.dispatch == PrefillDispatch::Joint &&
                  default_prefill_policy.ffn_tile == W8A8Tile::Auto);
    Graph graph;
    auto add = [&](const std::string& name, Shape shape) {
        Tensor t(shape);
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.at(i) = shape.size() == 1 ? 1.f : float(int(i * 13 % 31) - 15) / 256.f;
        graph.add_constant(name, t);
    };
    add("embedding", {64, 576});
    add("final_norm_scale", {576});
    add("lm_head", {576, 64});
    const std::string p = "layers.0.";
    for (auto key : {"attention_norm_scale", "ffn_norm_scale"})
        add(p + key, {576});
    for (auto key : {"query_weight", "out_weight"})
        add(p + key, {576, 576});
    for (auto key : {"key_weight", "value_weight"})
        add(p + key, {576, 192});
    for (auto key : {"up_weight", "gate_weight"})
        add(p + key, {576, 768});
    add(p + "down_weight", {768, 576});
    auto plan = DecoderPlan::llama(
        graph, {9, 1, 3}, {80, 1e-5f, 10000.f, WeightLayout::Int8Panel64, {64, false}});
    plan.preinterleave_w8a8();
    Tokens ids(67); // Nine O/Down panels, uneven row slices and ragged requests.
    for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = (17 * i) % 64;
    DecodeBatchWorkspace work;
    for (auto threads : {1, 4, 8}) {
        auto pool = std::make_shared<ThreadPool>(threads);
        std::vector<float> expected;
        std::size_t separate = 0;
        for (auto mode :
             {PrefillDispatch::Separate, PrefillDispatch::Joint, PrefillDispatch::Balanced}) {
            auto a = plan.create_context(), b = plan.create_context();
            for (auto ctx : {&a, &b}) {
                ctx->enable_w8a8();
                ctx->set_thread_pool(pool);
            }
            DecodeBatchProfile trace;
            pool->begin_dispatch_profile();
            std::vector<PrefillBatchChunk> chunks{{&a, ids.data(), 31}, {&b, ids.data() + 31, 36}};
            auto out = mode == PrefillDispatch::Joint
                           ? work.prefill(chunks, &trace)
                           : work.prefill(chunks, &trace, true, true, W8A8Tile::Auto, mode);
            const auto jobs = pool->end_dispatch_profile().submissions;
            const bool joint = threads > 1 && mode != PrefillDispatch::Separate;
            require(trace.layers.at(0).joint_groups == (joint ? 2u : 0u), "Prefill joint groups");
            std::vector<float> actual(out, out + 128);
            out = work.decode({{&a, 3}, {&b, 7}});
            actual.insert(actual.end(), out, out + 128);
            if (mode == PrefillDispatch::Separate) {
                expected = actual;
                separate = jobs;
            } else {
                require(jobs + joint == separate, "Prefill dispatch count");
                require(!std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)),
                        "Prefill joint dispatch logits or KV changed");
            }
        }
    }
}

void int4_decoder() {
    using namespace cpu;
    Graph graph;
    auto add = [&](const std::string& name, Shape shape) {
        Tensor t(shape);
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.at(i) = shape.size() == 1 ? 1.f : float(int(i * 13 % 31) - 15) / 64.f;
        graph.add_constant(name, t);
    };
    add("embedding", {64, 128});
    add("final_norm_scale", {128});
    add("lm_head", {128, 64});
    for (const std::string p : {"layers.0.", "layers.1."}) {
        for (auto key : {"attention_norm_scale", "ffn_norm_scale"})
            add(p + key, {128});
        for (auto key : {"query_weight", "out_weight", "up_weight", "gate_weight", "down_weight"})
            add(p + key, {128, 128});
        for (auto key : {"key_weight", "value_weight"})
            add(p + key, {128, 64});
    }
    auto make = [&](WeightLayout layout, Int4Overrides mixed = {}) {
        return DecoderPlan::llama(graph, {4, 2, 2}, {5, 1e-5f, 100.f, layout, {64, false}, mixed});
    };
    constexpr auto w4 = WeightLayout::Int4K4;
    constexpr auto w8 = WeightLayout::Int8Panel64;
    Int4Overrides mixed;
    mixed.int8_layers.resize(1);
    rejects<std::invalid_argument>([&] { make(w4, mixed); });
    mixed.int8_layers.resize(2);
    rejects<std::invalid_argument>([&] { make(w8, mixed); });
    auto low = make(w4), high = make(w8);
    high.preinterleave_w8a8();
    const auto base = low.packed_weight_bytes();
    auto original = low.create_context().prefill({1, 3});
    {
        auto live = low.create_context();
        rejects<std::logic_error>([&] { Int4Probe::exchange(low, high, 0, Projection::Key); });
    }
    rejects<std::out_of_range>([&] { Int4Probe::exchange(low, high, 2, Projection::Query); });
    // Alternate layers and mix precisions within both QKV and Up/Gate.
    for (std::size_t i = 0; i < LayerPrecision{}.size(); ++i) {
        mixed.int8_layers[i % 2][i] = true;
        Int4Probe::exchange(low, high, i % 2, static_cast<Projection>(i));
    }
    mixed.int8_head = true;
    Int4Probe::exchange(low, high, 0, Projection::Head);
    const auto cap = base + 128 * (384 + 384 + 64) / 2;
    mixed.max_packed_bytes = cap - 1;
    rejects<std::length_error>([&] { make(w4, mixed); });
    mixed.max_packed_bytes = cap;
    auto selective = make(w4, mixed);
    require(selective.packed_weight_bytes() == cap, "projection budget mismatch");
    {
        auto reference = low.create_context();
        reference.enable_w8a8(true, W8A8Kernel::Scalar);
        auto ctx = selective.create_context();
        ctx.set_thread_pool(std::make_shared<ThreadPool>(4));
        ctx.set_decode_teams({2, 1, 1, 2, 2, 2, 2, 1});
        ctx.enable_joint_decode();
        for (int i = 0; i < 4; ++i) {
            auto a = i ? reference.decode(i) : reference.prefill({1, 3});
            auto b = i ? ctx.decode(i) : ctx.prefill({1, 3});
            require(!std::memcmp(a.data(), b.data(), a.size_bytes()),
                    "selective precision logits mismatch");
        }
    }
    for (std::size_t i = 0; i < LayerPrecision{}.size(); ++i)
        Int4Probe::exchange(low, high, i % 2, static_cast<Projection>(i));
    Int4Probe::exchange(low, high, 0, Projection::Head);
    auto replay = low.create_context().prefill({1, 3});
    require(!std::memcmp(original.data(), replay.data(), original.size_bytes()),
            "ablation changed baseline");
    mixed.int8_attention = true;
    mixed.max_packed_bytes.reset();
    require(make(w4, mixed).packed_weight_bytes() == cap + 128 * 384 / 2,
            "global attention mask overlap");
    rejects<std::invalid_argument>([&] {
        DecoderPlan::llama(
            graph, {4, 1, 2}, {5, 1e-5f, 100.f, WeightLayout::Int4K4, {128, true}, {true, false}});
    });
    rejects<std::invalid_argument>([&] {
        DecoderPlan::llama(
            graph, {4, 1, 2}, {5, 1e-5f, 100.f, WeightLayout::Int8Panel64, {}, {false, true}});
    });
    auto check = [&](std::size_t group, bool fp, Int4Overrides mixed) {
        auto plan = DecoderPlan::llama(
            graph, {4, 1, 2}, {5, 1e-5f, 100.f, WeightLayout::Int4K4, {group, fp}, mixed});
        // All matrices have K=128. Attention and FFN each have 384 output columns.
        const auto scale = 128 / group * sizeof(float);
        const auto expected =
            384 * (64 + scale) + 384 * ((mixed.int8_attention ? 128 : 64) + scale) +
            64 * (fp ? 128 * sizeof(float) : (mixed.int8_head ? 128 : 64) + scale);
        require(plan.packed_weight_bytes() == expected, "mixed INT4 byte count");
        require(plan.preinterleaved() && !plan.int8_options(), "mixed plan incorrectly classified");
        plan.preinterleave_w8a8();
        auto ref = plan.create_context();
        auto ctx = plan.create_context();
        require(plan.preinterleaved() && ctx.w8a8_kernel(), "W4A8 not activated");
        rejects<std::logic_error>([&] { ctx.enable_w8a8(false); });
        ref.enable_w8a8(true, W8A8Kernel::Scalar);
        ctx.set_thread_pool(std::make_shared<ThreadPool>(3));
        ctx.set_decode_teams({2, 1, 1, 2, 2, 2, 2, 2});
        ctx.enable_joint_decode();
        for (int i = 0; i < 3; ++i) {
            auto a = i ? ref.decode(i) : ref.prefill({1, 3, 5});
            auto b = i ? ctx.decode(i) : ctx.prefill({1, 3, 5});
            require(!std::memcmp(a.data(), b.data(), a.size_bytes()), "joint W4A8 logits mismatch");
        }
        ctx.reset();
        ref.reset();
        auto a = ref.prefill({5, 4, 1});
        auto b = ctx.prefill({5, 4, 1});
        require(!std::memcmp(a.data(), b.data(), a.size_bytes()), "mixed replay mismatch");
    };
    for (std::size_t group : {32, 64, 128}) {
        for (bool attention : {false, true}) {
            check(group, false, {false, attention});
            check(group, false, {true, attention});
            check(group, true, {false, attention});
        }
    }
}

void int4_projection(int group) {
    using namespace cpu;
    constexpr int k = 132, n = 128;
    constexpr auto layout = WeightLayout::Int4K4;
    Tensor x({3, k}), w({n, k}), y({3, n});
    for (int t = 0; t < k; ++t) {
        for (int r = 0; r < 3; ++r)
            x.at({r, t}) = r == 0 ? 0.f : (t % group == 0 ? 127.f : float((t * 9 + r) % 255 - 127));
        for (int c = 0; c < n; ++c)
            w.at({c, t}) = c == 0 ? 0.f
                                  : (t % group == 0 ? -7.f : float((t * 3 + c) % 15 - 7)) *
                                        (1 << ((t / group + c) % 3));
    }
    PackedMatMulRhs packed(w, true, layout, group);
    require(packed.preinterleaved() && packed.row_stride() == 0 &&
                packed.size_bytes() == k * n / 2 + (1 + (k - 1) / group) * n * sizeof(float),
            "INT4 storage");
    ThreadPool pool(3, ThreadPolicy::Hybrid);
    for (auto kernel : {W8A8Kernel::Scalar, W8A8Kernel::Avx2, W8A8Kernel::AvxVnni}) {
        if (!w8a8_kernel_available(kernel))
            continue;
        W8A8Workspace ws(3, k, group, default_allocator(), kernel);
        ws.quantize(x);
        ws.project(packed, y, &pool, 3);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < n; ++c) {
                float dot = 0;
                for (int t = 0; t < k; ++t)
                    dot += x.at({r, t}) * w.at({c, t});
                require(y.at({r, c}) == dot, "INT4 projection differs from exact dense product");
            }
        }
    }
    rejects<std::invalid_argument>([&] { PackedMatMulRhs bad(Tensor({3, 64}), false, layout); });
    rejects<std::invalid_argument>([&] { PackedMatMulRhs bad(Tensor({4, 65}), false, layout); });
    rejects<std::invalid_argument>([&] { PackedMatMulRhs bad(w, true, layout, 16); });
    rejects<std::invalid_argument>([&] { matmul_packed_simd(x, packed, y); });
    w.at({0, 0}) = std::numeric_limits<float>::infinity();
    rejects<std::invalid_argument>([&] { PackedMatMulRhs bad(w, true, layout); });
}

void dynamic_int8(int group) {
    using namespace cpu;
    constexpr int k = 259, n = 513;
    Tensor storage({3, 2 * k}), w({k, n}), result({3, n}), parallel({3, n});
    for (int i = 0; i < k; ++i) {
        storage.at({0, 2 * i}) = 0.f;
        storage.at({1, 2 * i}) = ((i * 17) % 23 - 11) * (1 + i / group) / 13.f;
        storage.at({2, 2 * i}) = -127.f;
        for (int c = 0; c < n; ++c)
            w.at({i, c}) = c == 0 ? 127.f : ((i * 7 + c * 11) % 59 - 29) / 19.f;
    }
    auto input = storage.slice(1, 0, 2 * k, 2);
    PackedMatMulRhs packed(w, false, WeightLayout::Int8Panel64, group);
    W8A8Workspace scratch(3, k, group);
    rejects<std::logic_error>([&] { scratch.project(packed, result); });
    scratch.quantize(input);
    scratch.project(packed, result);
    ThreadPool pool(3, ThreadPolicy::Fixed);
    scratch.project(packed, parallel, &pool);
    require(!std::memcmp(result.data(), parallel.data(), result.size_bytes()),
            "parallel W8A8 mismatch");
    packed.preinterleave_w8a8();
    scratch.project(packed, parallel, &pool);
    require(!std::memcmp(result.data(), parallel.data(), result.size_bytes()),
            "parallel K4 mismatch");
    for (auto team : {1u, 2u, 3u, 8u}) {
        scratch.project(packed, parallel, &pool, team);
        require(!std::memcmp(result.data(), parallel.data(), result.size_bytes()),
                "explicit team mismatch");
    }
    // Independent dense reference, with no access to packed bytes or stored scales.
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < n; ++c) {
            float reference = 0, fused = 0;
            for (int start = 0; start < k; start += group) {
                const int end = std::min(k, start + group);
                float a = 0, b = 0;
                for (int i = start; i < end; ++i) {
                    a = std::max(a, std::abs(input.at({r, i})));
                    b = std::max(b, std::abs(w.at({i, c})));
                }
                if (!a || !b)
                    continue;
                a /= 127.f;
                b /= 127.f;
                int dot = 0;
                for (int i = start; i < end; ++i)
                    dot +=
                        int(std::round(input.at({r, i}) / a)) * int(std::round(w.at({i, c}) / b));
                reference += dot * (a * b);
                fused = std::fma(static_cast<float>(dot), a * b, fused);
            }
            // Native kernels may contract the group accumulation even when
            // the test executable is compiled without native ISA flags.
            const float actual = result.at({r, c});
            require(std::abs(actual - reference) <= 1e-5f * (1 + std::abs(reference)) ||
                        std::abs(actual - fused) <= 1e-5f * (1 + std::abs(fused)),
                    "W8A8 dense reference mismatch");
        }
    }
    rejects<std::invalid_argument>([&] { scratch.project(PackedMatMulRhs(w), result); });
    rejects<std::invalid_argument>([&] { scratch.project(packed, storage); });
    rejects<std::invalid_argument>([&] { scratch.quantize(storage); });
    for (float bad :
         {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        input.at({2, k - 1}) = bad;
        rejects<std::invalid_argument>([&] { scratch.quantize(input); });
        rejects<std::logic_error>([&] { scratch.project(packed, result); });
    }
}

int main() try {
    prefill_vnni_tiles();
    prefill_projection_teams();
    batch_quantization();
    integer_dot_kernels();
    prefill_dispatch();
    int4_decoder();
    for (int group : {32, 64, 128})
        int4_projection(group);
    for (int group : {32, 64, 128})
        dynamic_int8(group);
    for (int group : {32, 64, 128})
        int8_weights(group);
    panel_weights();
    thread_pool_contract(cpu::ThreadPolicy::Fixed);
    thread_pool_contract(cpu::ThreadPolicy::Adaptive);
    thread_pool_contract(cpu::ThreadPolicy::Hybrid);
    thread_pool_contract(cpu::ThreadPolicy::Hybrid, 12);
    thread_pool_contract(cpu::ThreadPolicy::Fixed, 12);
    thread_pool_contract(cpu::ThreadPolicy::Hybrid, 40, cpu::SpinPolicy::Adaptive);
    thread_pool_contract(cpu::ThreadPolicy::Fixed, 0, cpu::SpinPolicy::Adaptive);
    spin_budget();
    spin_transitions(cpu::SpinPolicy::Fixed);
    spin_transitions(cpu::SpinPolicy::Adaptive);
    thread_pool_contract(cpu::ThreadPolicy::Fixed, 8, cpu::SpinPolicy::LoadAware);
    spin_transitions(cpu::SpinPolicy::LoadAware);
    hybrid_teams();
    projection_scheduler();
    adaptive_teams();
    parallel_projections();
    short_prefill_shapes();
    stacked({4, 2, 2}, 64, true);
    stacked({4, 2, 2}, 72, true);
    prefill_shapes();
    gemv_shapes();
    stacked({4, 2, 2}, 16, true);
    stacked({4, 3, 1}, 8, true);
    stacked({2, 1}, 12, true);
    stacked({2, 1});
    stacked({1, 3});
    stacked({3, 2});
    stacked({6, 2});
    stacked({4, 2, 2}, 16);
    stacked({6, 3, 2}, 12);
    stacked({4, 2, 1}, 8);
    stacked({4, 1, 4}, 8);
    check_model("graph_transformer");
    check_model("graph_transformer_h6");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
