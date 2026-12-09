#include "tinyinfer/backend/cpu/incremental_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>

using namespace tinyinfer;

namespace {
struct Counter final : Allocator {
    std::size_t calls = 0, bytes = 0;
    std::string_view name() const noexcept override { return "decode-bench"; }
    void* allocate(std::size_t n, std::size_t alignment) override {
        ++calls;
        bytes += n;
        return default_allocator()->allocate(n, alignment);
    }
    void deallocate(void* p, std::size_t n, std::size_t alignment) noexcept override {
        default_allocator()->deallocate(p, n, alignment);
    }
};

cpu::DecoderPlan make_plan(int h, int capacity) {
    Graph graph;
    std::mt19937 rng(42);
    auto add = [&](const char* name, Shape shape) {
        Tensor t(shape);
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.at(i) = shape.size() == 1 ? 1.f : (int(rng() % 201) - 100) * 0.0005f;
        graph.add_constant(name, std::move(t));
    };
    add("embedding", {256, h});
    add("position", {capacity, h});
    add("norm_scale", {h});
    for (auto name : {"query_weight", "key_weight", "value_weight", "out_weight"})
        add(name, {h, h});
    add("up_weight", {h, 4*h});
    add("down_weight", {4*h, h});
    add("lm_head", {h, 256});
    return cpu::DecoderPlan(graph);
}

template<class F>
double timed(F&& work) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    work();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

double median(std::vector<double>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size()/2];
}

void run(int h, int length) {
    constexpr int steps = 8;
    const auto plan = make_plan(h, length + steps);
    auto count = std::make_shared<Counter>();
    auto ctx = plan.create_context(count);
    auto replay = plan.create_context();
    const auto scratch = count->bytes - 2 * (length + steps) * h * sizeof(float);
    std::vector<std::int32_t> prompt(length);
    for (int i = 0; i < length; ++i) prompt[i] = i % 256;
    std::vector<double> prefill, decode, recompute;
    for (int trial = -2; trial < 11; ++trial) {
        ctx.reset();
        auto prefix = prompt;
        const auto rows = ctx.projected_rows();
        const auto calls = count->calls;
        const double p = timed([&]{ ctx.prefill(prompt); });
        double d = 0, r = 0;
        for (int i = 0; i < steps; ++i) {
            prefix.push_back(200 + i);
            replay.reset();
            Tensor actual, reference;
            d += timed([&]{ actual = ctx.decode(prefix.back()); });
            r += timed([&]{ reference = replay.prefill(prefix); });
            for (std::size_t j = 0; j < actual.numel(); ++j)
                if (std::abs(actual.at(j) - reference.at(j)) > 1e-5f * (1 + std::abs(reference.at(j))))
                    throw std::runtime_error("replay mismatch");
        }
        if (ctx.projected_rows() - rows != prefix.size()) throw std::runtime_error("KV replay");
        if (trial < 0) continue;
        prefill.push_back(p);
        decode.push_back(d / steps);
        recompute.push_back(r / steps);
        if (trial == 10)
            std::cout << h << ',' << length << ',' << scratch << ',' << count->calls - calls
                      << ',' << median(prefill) << ',' << median(decode) << ',' << median(recompute) << '\n';
    }
}
}  // namespace

int main() {
    std::cout << "hidden,prompt,scratch_bytes,ctx_allocs_per_sequence,prefill_us,decode_us,replay_us\n";
    for (int h : {32, 128})
        for (int length : {8, 64, 256}) run(h, length);
}
