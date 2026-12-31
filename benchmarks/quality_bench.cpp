#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Tokens = std::vector<std::int32_t>;
using Clock = std::chrono::steady_clock;
struct Sample {
    std::string kind, name;
    Tokens ids, reference;
};
struct Variant {
    std::string name;
    MpfxDecoder model;
    bool w8a8 = false;
};

int best(const Tensor& y) {
    const auto* p = y.data<float>();
    return static_cast<int>(std::max_element(p, p + y.numel()) - p);
}

double nll(const Tensor& y, int target, int top) {
    const auto* p = y.data<float>();
    double sum = 0;
    for (std::size_t j = 0; j < y.numel(); ++j)
        sum += std::exp(double(p[j]) - p[top]);
    return std::log(sum) + (double(p[top]) - p[target]);
}

void evaluate(Variant& variant, std::vector<Sample>& samples) {
    auto ctx = variant.model.plan.create_context();
    ctx.enable_w8a8(variant.w8a8);
    if (variant.w8a8)
        std::cerr << "W8A8 workspace bytes: " << ctx.w8a8_workspace_bytes() << '\n';
    const auto& c = variant.model.config;
    const auto packed = variant.model.plan.packed_weight_bytes();
    const auto rest = sizeof(float) * c.hidden * (std::size_t(c.vocabulary) + 2 * c.layers + 1);
    std::cout << variant.name << " bytes " << packed << ' ' << packed + rest << '\n';
    for (auto& sample : samples) {
        ctx.reset();
        const auto& ids = sample.ids;
        for (auto id : ids)
            if (id < 0 || id >= c.vocabulary)
                throw std::invalid_argument("token outside vocabulary");
        std::cout << variant.name << ' ' << sample.kind << ' ' << sample.name;
        if (sample.kind == "text") {
            double loss = 0;
            int matches = 0;
            for (std::size_t i = 1; i < ids.size(); ++i) {
                const auto y = i == 1 ? ctx.prefill({ids.front()}) : ctx.decode(ids[i - 1]);
                const int top = best(y);
                loss += nll(y, ids[i], top);
                if (variant.name == "fp32")
                    sample.reference.push_back(top);
                matches += top == sample.reference.at(i - 1);
            }
            if (!std::isfinite(loss))
                throw std::runtime_error("non-finite loss");
            std::cout << ' ' << ids.size() - 1 << ' ' << loss << ' ' << matches;
        } else {
            auto y = ctx.prefill(ids);
            for (int i = 0; i < 32; ++i) {
                const int token = best(y);
                std::cout << ' ' << token;
                if (token == c.eos || i == 31)
                    break;
                y = ctx.decode(token);
            }
        }
        std::cout << std::endl;
    }
}

void time_forward(const Variant& v, const Tokens& ids, int trial) {
    auto ctx = v.model.plan.create_context();
    ctx.enable_w8a8(v.w8a8);
    const Tokens prompt(ids.begin(), ids.begin() + 32);
    const auto start = Clock::now();
    auto y = ctx.prefill(prompt);
    const auto first = Clock::now();
    for (int i = 32; i < 40; ++i)
        y = ctx.decode(ids[i]);
    const auto end = Clock::now();
    if (trial >= 0)
        std::cout << v.name << " time " << trial << ' '
                  << std::chrono::duration<double, std::milli>(first - start).count() << ' '
                  << std::chrono::duration<double, std::milli>(end - first).count() / 8
                  << std::endl;
}
} // namespace

int main(int argc, char** argv) try {
    const bool dynamic = argc == 4 && std::string(argv[3]) == "--w8a8";
    if (argc != 3 && !dynamic)
        throw std::invalid_argument(
            "usage: tinyinfer_quality_bench model.mpf samples.txt [--w8a8]");
    std::ifstream in(argv[2]);
    std::vector<Sample> samples;
    for (std::string line; std::getline(in, line);) {
        std::istringstream row(line);
        Sample sample;
        row >> sample.kind >> sample.name;
        for (int id; row >> id;)
            sample.ids.push_back(id);
        if (!row.eof() || (sample.kind != "text" && sample.kind != "chat") ||
            sample.ids.size() < 2 || sample.ids.size() > 224)
            throw std::invalid_argument("invalid quality sample");
        samples.push_back(std::move(sample));
    }
    if (samples.empty() || samples.front().kind != "text" || samples.front().ids.size() < 40)
        throw std::invalid_argument("first text must have at least 40 tokens");
    std::cout << std::setprecision(12);
    std::vector<Variant> variants;
    variants.push_back({"fp32", load_mpfx_decoder(argv[1], 256, WeightLayout::Panel64)});
    if (dynamic) {
        auto model = load_mpfx_decoder(argv[1], 256, WeightLayout::Int8Panel64);
        variants.push_back({"w8a32", model});
        variants.push_back({"w8a8", model, true});
    } else {
        for (std::size_t group : {32, 64, 128})
            for (bool mixed : {false, true})
                variants.push_back(
                    {"g" + std::to_string(group) + (mixed ? "_fp" : "_i8"),
                     load_mpfx_decoder(argv[1], 256, WeightLayout::Int8Panel64, {group, mixed})});
    }
    for (auto& variant : variants)
        evaluate(variant, samples);
    // Rotate through each slot equally. Keep construction and scoring out of timing.
    const int count = static_cast<int>(variants.size());
    for (int trial = -1; trial < (dynamic ? 2 * count : count); ++trial)
        for (int slot = 0; slot < count; ++slot)
            time_forward(variants[(slot + trial + count) % count], samples.front().ids, trial);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
