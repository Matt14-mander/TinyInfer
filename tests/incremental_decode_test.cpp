#include "tinyinfer/tinyinfer.h"

#include <array>
#include <cassert>
#include <cmath>
#include <filesystem>

using namespace tinyinfer;

namespace {
using Tokens = std::array<std::int32_t, 3>;

Tensor full_logits(const Model& model, const Tokens& ids) {
    ExecutionContext context(model.graph());
    auto input = Tensor::from_vector({3,5}, std::vector<float>(15));
    for (int i = 0; i < 3; ++i) input.at({i, ids[i]}) = 1;
    context.bind_input(model.input_id("tokens"), std::move(input));
    CpuBackend backend;
    Executor(backend).run(model.graph(), context);
    return context.output(model.output_id("logits"));
}

void check_row(const Tensor& actual, const Tensor& full, int position) {
    assert(actual.shape() == Shape{5});
    for (int i = 0; i < 5; ++i) {
        const float ref = full.at({position, i});
        assert(std::abs(actual.at(i) - ref) <= 1e-5F * (1 + std::abs(ref)));
    }
}

template<class Error, class F>
void rejects(F&& f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("expected incremental decoder exception");
}

class FailNextAllocation final : public Allocator {
public:
    bool armed = false;
    std::string_view name() const noexcept override { return "decoder-test"; }
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        if (armed) { armed = false; throw std::bad_alloc(); }
        return default_allocator()->allocate(bytes, alignment);
    }
    void deallocate(void* p, std::size_t bytes, std::size_t alignment) noexcept override {
        default_allocator()->deallocate(p, bytes, alignment);
    }
};

void splits(const cpu::DecoderPlan& plan, const Tokens& ids, const Tensor& full) {
    for (int prompt = 1; prompt <= 3; ++prompt) {
        auto ctx = plan.create_context();
        const auto first = ctx.prefill({ids.begin(), ids.begin() + prompt});
        check_row(first, full, prompt - 1);
        assert(ctx.length() == static_cast<std::size_t>(prompt));
        assert(ctx.projected_rows() == ctx.length());
        for (int t = prompt; t < 3; ++t) {
            check_row(ctx.decode(ids[t]), full, t);
            assert(ctx.length() == static_cast<std::size_t>(t + 1));
            assert(ctx.projected_rows() == ctx.length());
        }
        rejects<std::length_error>([&]{ ctx.decode(0); });
        assert(ctx.length() == 3);
        ctx.reset();
        check_row(first, full, prompt - 1);
    }
}

void retry_and_isolation(const Model& model, const cpu::DecoderPlan& plan) {
    const auto full_a = full_logits(model, {0,2,4});
    const auto full_b = full_logits(model, {3,2,1});
    const auto alloc = std::make_shared<FailNextAllocation>();
    auto a = plan.create_context(alloc);
    auto b = plan.create_context();
    rejects<std::logic_error>([&]{ a.decode(0); });
    rejects<std::invalid_argument>([&]{ a.prefill({}); });
    rejects<std::invalid_argument>([&]{ a.prefill({0,5}); });
    rejects<std::length_error>([&]{ a.prefill({0,1,2,3}); });
    assert(a.length() == 0 && a.projected_rows() == 0);

    alloc->armed = true;
    rejects<std::bad_alloc>([&]{ a.prefill({4,1}); });
    assert(a.length() == 0 && a.projected_rows() == 2);
    const auto first_a = a.prefill({0});
    check_row(first_a, full_a, 0);
    check_row(b.prefill({3,2}), full_b, 1);
    rejects<std::logic_error>([&]{ a.prefill({0}); });
    rejects<std::invalid_argument>([&]{ a.decode(-1); });
    assert(a.length() == 1 && a.projected_rows() == 3);

    alloc->armed = true;
    rejects<std::bad_alloc>([&]{ a.decode(4); });
    assert(a.length() == 1 && a.projected_rows() == 4);
    check_row(a.decode(2), full_a, 1);
    check_row(a.decode(4), full_a, 2);
    a.reset();
    a.reset();
    assert(a.length() == 0);
    check_row(a.prefill({3,2,1}), full_b, 2);
    check_row(b.decode(1), full_b, 2);
    check_row(first_a, full_a, 0);
}
}  // namespace

int main() {
    const auto model = onnx::OnnxImporter{}.load(std::filesystem::path(TINYINFER_TEST_SOURCE_DIR) /
                                                  "fixtures/graph_transformer.onnx");
    cpu::DecoderPlan plan(model.graph());
    for (Tokens ids : {Tokens{0,2,4}, Tokens{0,2,1}, Tokens{3,2,4}})
        splits(plan, ids, full_logits(model, ids));
    retry_and_isolation(model, plan);
    auto survivor = cpu::DecoderPlan(model.graph()).create_context();
    check_row(survivor.prefill({0,2}), full_logits(model, {0,2,4}), 1);
}
