#include "tinyinfer/backend/cpu/incremental_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <string_view>

using namespace tinyinfer;

namespace {
struct Counter final : Allocator {
    std::size_t calls = 0, bytes = 0;
    std::string_view name() const noexcept override {
        return "decode-bench";
    }
    void* allocate(std::size_t n, std::size_t alignment) override {
        ++calls;
        bytes += n;
        return default_allocator()->allocate(n, alignment);
    }
    void deallocate(void* p, std::size_t n, std::size_t alignment) noexcept override {
        default_allocator()->deallocate(p, n, alignment);
    }
};

cpu::DecoderPlan make_plan(int h, int capacity, cpu::DecoderConfig config, bool stacked) {
    const auto kv_width = (h / config.heads) * config.kv_heads.value_or(config.heads);
    Graph graph;
    std::mt19937 rng(42);
    auto add = [&](const std::string& name, Shape shape) {
        Tensor t(shape);
        for (std::size_t i = 0; i < t.numel(); ++i)
            t.at(i) = shape.size() == 1 ? 1.f : (int(rng() % 201) - 100) * 0.0005f;
        graph.add_constant(name, std::move(t));
    };
    add("embedding", {256, h});
    add("position", {capacity, h});
    add(stacked ? "final_norm_scale" : "norm_scale", {h});
    for (int i = 0; i < config.layers; ++i) {
        const auto prefix = stacked ? "layers." + std::to_string(i) + "." : "";
        if (stacked) {
            add(prefix + "attention_norm_scale", {h});
            add(prefix + "ffn_norm_scale", {h});
        }
        add(prefix + "query_weight", {h, h});
        add(prefix + "key_weight", {h, kv_width});
        add(prefix + "value_weight", {h, kv_width});
        add(prefix + "out_weight", {h, h});
        add(prefix + "up_weight", {h, 4 * h});
        add(prefix + "down_weight", {4 * h, h});
    }
    add("lm_head", {h, 256});
    return stacked ? cpu::DecoderPlan(graph, config) : cpu::DecoderPlan(graph);
}

template <class F> double timed(F&& work) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    work();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

double median(std::vector<double>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void run(int h, int length, cpu::DecoderConfig config = {1, 1}, bool stacked = false) {
    constexpr int steps = 8;
    const auto plan = make_plan(h, length + steps, config, stacked);
    auto count = std::make_shared<Counter>();
    auto ctx = plan.create_context(count);
    auto replay = plan.create_context();
    const auto kv_width = (h / config.heads) * config.kv_heads.value_or(config.heads);
    const auto kv = 2 * config.layers * (length + steps) * kv_width * sizeof(float);
    const auto scratch = count->bytes - kv;
    const auto chunk = std::min<std::int64_t>(length + steps, cpu::DecoderPlan::default_chunk_size);
    if (scratch != (12 * h * chunk + 2 * (length + steps)) * sizeof(float))
        throw std::runtime_error("unexpected workspace size");
    std::vector<std::int32_t> prompt(length);
    for (int i = 0; i < length; ++i)
        prompt[i] = i % 256;
    std::vector<double> prefill, decode, recompute;
    std::vector<Tensor> expected;
    if (stacked) {
        // Keep replay out of the incremental loop so it cannot disturb the KV working set.
        for (int trial = -1; trial < 3; ++trial) {
            auto prefix = prompt;
            double total = 0;
            for (int i = 0; i < steps; ++i) {
                prefix.push_back(200 + i);
                replay.reset();
                Tensor result;
                total += timed([&] { result = replay.prefill(prefix); });
                if (trial == -1)
                    expected.push_back(std::move(result));
            }
            if (trial >= 0)
                recompute.push_back(total / steps);
        }
    }
    for (int trial = -2; trial < 11; ++trial) {
        ctx.reset();
        auto prefix = prompt;
        const auto rows = ctx.projected_rows();
        const auto calls = count->calls;
        const double p = timed([&] { ctx.prefill(prompt); });
        double d = 0, r = 0;
        for (int i = 0; i < steps; ++i) {
            prefix.push_back(200 + i);
            if (!stacked)
                replay.reset();
            Tensor actual, result;
            d += timed([&] { actual = ctx.decode(prefix.back()); });
            if (!stacked)
                r += timed([&] { result = replay.prefill(prefix); });
            const auto& reference = stacked ? expected[i] : result;
            for (std::size_t j = 0; j < actual.numel(); ++j)
                if (std::abs(actual.at(j) - reference.at(j)) >
                    1e-5f * (1 + std::abs(reference.at(j))))
                    throw std::runtime_error("replay mismatch");
        }
        if (ctx.projected_rows() - rows != prefix.size() * config.layers)
            throw std::runtime_error("KV replay");
        if (trial < 0)
            continue;
        prefill.push_back(p);
        decode.push_back(d / steps);
        if (!stacked)
            recompute.push_back(r / steps);
        if (count->calls - calls != steps + 1)
            throw std::runtime_error("unexpected allocation count");
        if (trial == 10) {
            if (config.kv_heads)
                std::cout << *config.kv_heads << ',';
            if (stacked)
                std::cout << config.heads << ',' << config.layers << ',' << kv << ',';
            std::cout << h << ',' << length << ',' << scratch << ',' << count->calls - calls << ','
                      << median(prefill) << ',' << median(decode) << ',' << median(recompute)
                      << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        if (argc == 2 && std::string_view(argv[1]) == "--gqa") {
            std::cout << "kv_heads,heads,layers,kv_bytes,hidden,prompt,scratch_bytes,ctx_allocs_"
                         "per_sequence,"
                         "prefill_us,decode_us,replay_us\n";
            for (int kv_heads : {8, 4, 2, 1})
                for (int length : {64, 256})
                    run(128, length, {8, 2, kv_heads}, true);
            return 0;
        }
        if (argc != 2 || std::string_view(argv[1]) != "--stacked") {
            std::cerr << "usage: tinyinfer_incremental_bench [--stacked|--gqa]\n";
            return 2;
        }
        std::cout << "heads,layers,kv_bytes,hidden,prompt,scratch_bytes,ctx_allocs_per_sequence,"
                     "prefill_us,decode_us,replay_us\n";
        for (auto config : {cpu::DecoderConfig{1, 1}, {4, 1}, {8, 1}, {4, 2}, {4, 4}})
            for (int length : {8, 64, 256})
                run(128, length, config, true);
        return 0;
    }
    std::cout
        << "hidden,prompt,scratch_bytes,ctx_allocs_per_sequence,prefill_us,decode_us,replay_us\n";
    for (int h : {32, 128})
        for (int length : {8, 64, 256})
            run(h, length);
}
