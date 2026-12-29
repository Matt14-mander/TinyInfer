#include "miniprefix/model.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Tokens = std::vector<std::int32_t>;
constexpr int steps = 8, capacity = 64 + steps;
constexpr double atol = 1e-3, rtol = 1e-4;

struct Difference {
    double max_abs = 0, sum = 0, dot = 0, aa = 0, bb = 0;
    std::size_t violations = 0, worst = 0;

    void compare(const float* a, const float* b, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            const double x = a[i], y = b[i];
            if (!std::isfinite(x) || !std::isfinite(y))
                throw std::runtime_error("nonfinite logits");
            const double diff = std::abs(x - y);
            if (diff > max_abs) {
                max_abs = diff;
                worst = i;
            }
            sum += diff;
            violations += diff > atol + rtol * std::abs(y);
            dot += x * y;
            aa += x * x;
            bb += y * y;
        }
    }

    double cosine() const {
        return aa && bb ? dot / std::sqrt(aa * bb) : double(aa == bb);
    }
};

template <class F> double elapsed_ms(F work) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    work();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool run(tinyinfer::cpu::DecodeContext& ctx,
         miniprefix::ModelRunner& runner,
         const Tokens& tokens,
         int prompt,
         int trial) {
    const std::string id = "compare";
    ctx.reset();
    runner.create(id);
    const auto rows = ctx.projected_rows();
    const auto& config = runner.config();
    bool pass = true;
    for (int step = 0; step <= steps; ++step) {
        const int end = prompt + step;
        Tokens input(tokens.begin() + (step ? end - 1 : 0), tokens.begin() + end);
        tinyinfer::Tensor logits;
        std::vector<float> ref;
        double dense = 0, paged = 0;
        auto tiny = [&] {
            dense =
                elapsed_ms([&] { logits = step ? ctx.decode(input.front()) : ctx.prefill(input); });
        };
        auto mini = [&] { paged = elapsed_ms([&] { ref = runner.append(id, input); }); };
        if (trial % 2 == 0) {
            tiny();
            mini();
        } else {
            mini();
            tiny();
        }
        const auto n = ref.size();
        if (n != static_cast<std::size_t>(config.vocabulary) || logits.numel() != n ||
            ctx.length() != static_cast<std::size_t>(end) ||
            ctx.projected_rows() - rows != ctx.length() * config.layers)
            throw std::runtime_error("unexpected vocabulary or KV progress");
        const auto* data = logits.data<float>();
        Difference diff;
        diff.compare(data, ref.data(), n);
        const auto a = std::max_element(data, data + n) - data;
        const auto b = std::max_element(ref.begin(), ref.end()) - ref.begin();
        pass &= !diff.violations && a == b;
        if (trial >= 0)
            std::cout << prompt << ',' << trial << ',' << step << ',' << dense << ',' << paged
                      << ',' << n << ',' << diff.max_abs << ',' << diff.sum / n << ','
                      << diff.cosine() << ',' << diff.worst << ',' << diff.violations << ',' << a
                      << ',' << b << '\n';
    }
    runner.release(id);
    if (runner.stats().live_sequences || runner.stats().kv_live_blocks)
        throw std::runtime_error("MiniPrefix KV not released");
    return pass;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 3)
        throw std::invalid_argument("usage: tinyinfer_mpfx_compare model.mpf [chunk_size]");
    auto chunk = tinyinfer::cpu::DecoderPlan::default_chunk_size;
    if (argc == 3) {
        std::size_t end = 0;
        chunk = std::stoll(argv[2], &end);
        if (argv[2][end] || chunk <= 0)
            throw std::invalid_argument("invalid chunk size");
    }
    auto model = tinyinfer::cpu::load_mpfx_decoder(argv[1], capacity);
    auto ctx = model.plan.create_context(tinyinfer::default_allocator(), chunk);
    auto runner =
        miniprefix::make_cpu_runner(miniprefix::ModelWeights::load(argv[1]), capacity, {16, 5, 0});
    Tokens tokens;
    for (int i = 0; i < capacity; ++i)
        tokens.push_back((1 + 123 * i + 17 * i * i) % model.config.vocabulary);
    std::cout << std::setprecision(12)
              << "prompt,trial,step,tinyinfer_ms,miniprefix_ms,vocab,max_abs,mean_abs,cosine,"
                 "worst_index,violations,tinyinfer_top1,miniprefix_top1\n";
    bool pass = true;
    for (int prompt : {1, 15, 64}) {
        for (int trial = -1; trial < 4; ++trial)
            pass &= run(ctx, *runner, tokens, prompt, trial);
        std::cout.flush();
    }
    if (!pass)
        std::cerr << "logit tolerance or top-1 mismatch\n";
    return pass ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
