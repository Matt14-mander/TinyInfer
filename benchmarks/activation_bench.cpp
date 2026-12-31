#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int32_t>;
constexpr int steps = 8;
struct Text {
    std::string name;
    Tokens ids;
};
struct Result {
    std::array<Tensor, steps + 1> logits;
    std::array<DecodeProfile, steps + 1> profile{};
    double prefill_ms, decode_ms;
};

Result run(DecodeContext& ctx, const Tokens& prompt, const Tokens& text, bool profile) {
    ctx.reset();
    Result r;
    const auto start = Clock::now();
    r.logits[0] = ctx.prefill(prompt, profile ? &r.profile[0] : nullptr);
    const auto first = Clock::now();
    for (int i = 1; i <= steps; ++i)
        r.logits[i] = ctx.decode(text[prompt.size() + i - 1], profile ? &r.profile[i] : nullptr);
    const auto end = Clock::now();
    r.prefill_ms = std::chrono::duration<double, std::milli>(first - start).count();
    r.decode_ms = std::chrono::duration<double, std::milli>(end - first).count() / steps;
    return r;
}

void check(const Result& ref, const Result& r) {
    for (int i = 0; i <= steps; ++i) {
        const auto& a = ref.logits[i];
        const auto& b = r.logits[i];
        if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
            throw std::runtime_error("replay or thread count changed logits at step " +
                                     std::to_string(i));
    }
}

void errors(const std::string& key, const Result& ref, const Result& candidate, int vocab) {
    for (int step = 0; step <= steps; ++step) {
        const auto& a = ref.logits[step];
        const auto& b = candidate.logits[step];
        if (a.shape() != b.shape() || a.numel() != static_cast<std::size_t>(vocab))
            throw std::runtime_error("wrong vocabulary size");
        const auto* x = a.data<float>();
        const auto* y = b.data<float>();
        double l1 = 0, sq = 0, peak = 0, xx = 0, yy = 0, xy = 0;
        for (int i = 0; i < vocab; ++i) {
            const double u = x[i], v = y[i], d = std::abs(u - v);
            if (!std::isfinite(d))
                throw std::runtime_error("nonfinite output");
            l1 += d;
            sq += d * d;
            peak = std::max(peak, d);
            xx += u * u;
            yy += v * v;
            xy += u * v;
        }
        if (!xx || !yy)
            throw std::runtime_error("zero logit norm");
        std::cout << "error," << key << ',' << step << ',' << vocab << ',' << l1 / vocab << ','
                  << std::sqrt(sq / vocab) << ',' << peak << ',' << std::sqrt(sq / xx) << ','
                  << xy / std::sqrt(xx * yy) << ',' << std::max_element(x, x + vocab) - x << ','
                  << std::max_element(y, y + vocab) - y << '\n';
    }
}

void breakdown(const std::string& key, const Result& r, bool prefill) {
    double qkvo = 0, ffn = 0, head = 0, quant = 0, attention = 0;
    const int count = prefill ? 1 : steps;
    for (int i = 0; i < count; ++i) {
        const auto& p = r.profile[i + (prefill ? 0 : 1)];
        qkvo += p.qkv_ns + p.output_ns;
        ffn += p.up_gate_ns + p.down_ns;
        head += p.head_ns;
        quant += p.quantize_ns;
        attention += p.attention_ns;
    }
    const double ns = 1e6 * count;
    std::cout << "profile," << key << (prefill ? ",prefill," : ",decode,")
              << (prefill ? r.prefill_ms : r.decode_ms) << ',' << qkvo / ns << ',' << ffn / ns
              << ',' << head / ns << ',' << quant / ns << ',' << attention / ns << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    const bool layout = argc == 4 && std::string(argv[3]) == "--layout";
    if (argc != 3 && !layout)
        throw std::invalid_argument(
            "usage: tinyinfer_activation_bench model.mpfq samples.txt [--layout]");
    std::ifstream in(argv[2]);
    std::vector<Text> texts;
    for (std::string line; std::getline(in, line);) {
        std::istringstream row(line);
        std::string kind;
        Text text;
        row >> kind >> text.name;
        if (kind != "text")
            continue;
        for (int id; row >> id;)
            text.ids.push_back(id);
        if (!row.eof() || text.ids.size() < 64 + steps || text.name.find(',') != std::string::npos)
            throw std::invalid_argument("invalid or short text sample");
        texts.push_back(std::move(text));
    }
    if (texts.empty())
        throw std::invalid_argument("no text samples");
    auto model = load_mpfx_decoder(argv[1], 72);
    const auto opt = model.plan.int8_options();
    if (!opt || opt->group_size != 128 || opt->fp32_head)
        throw std::invalid_argument("expected MPFQ G128 INT8 head");
    auto baseline = model.plan.create_context();
    std::optional<MpfxDecoder> prepared;
    if (layout) {
        baseline.enable_w8a8();
        prepared.emplace(load_mpfx_decoder(argv[1], 72));
        prepared->plan.preinterleave_w8a8();
    }
    auto quant = (layout ? prepared->plan : model.plan).create_context();
    quant.enable_w8a8();
    if (layout && baseline.w8a8_kernel() != quant.w8a8_kernel())
        throw std::runtime_error("different kernels in layout comparison");
    std::cerr << "W8A8 kernel: "
              << (quant.w8a8_kernel() == W8A8Kernel::AvxVnni ? "AVX-VNNI"
                  : quant.w8a8_kernel() == W8A8Kernel::Avx2  ? "AVX2"
                                                             : "scalar")
              << '\n';
    std::cout << std::setprecision(12);
    auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid);
    for (int length : {8, 32, 64}) {
        for (const auto& text : texts) {
            const Tokens prompt(text.ids.begin(), text.ids.begin() + length);
            const auto key = text.name + "," + std::to_string(length);
            std::array<Result, 2> reference;
            for (int threads : {1, 16}) {
                baseline.set_thread_pool(threads == 1 ? nullptr : pool);
                quant.set_thread_pool(threads == 1 ? nullptr : pool);
                // Warm up each context. Record profiles separately from latency.
                for (int trial = -1; trial < 6; ++trial) {
                    for (int slot : {0, 1}) {
                        const int id = (trial + 2 + slot) % 2;
                        auto result = run(id ? quant : baseline, prompt, text.ids, trial >= 4);
                        if (threads == 1 && trial == -1)
                            reference[id] = std::move(result);
                        else
                            check(reference[id], result);
                        if (trial < 0)
                            continue;
                        const auto label =
                            layout ? (id ? ",k4" : ",panel64") : (id ? ",w8a8" : ",w8a32");
                        const auto tag = key + "," + std::to_string(threads) + "," +
                                         std::to_string(trial) + "," + std::to_string(slot) + label;
                        if (trial < 4)
                            std::cout << "time," << tag << ',' << result.prefill_ms << ','
                                      << result.decode_ms << '\n';
                        else {
                            breakdown(tag, result, true);
                            breakdown(tag, result, false);
                        }
                    }
                }
            }
            if (layout)
                check(reference[0], reference[1]);
            errors(key, reference[0], reference[1], model.config.vocabulary);
            std::cout.flush();
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
