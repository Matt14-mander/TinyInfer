#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Result {
    double prefill = 0, decode = 0, attention_proj = 0, ffn = 0, head = 0;
    std::vector<Tensor> logits;
};

Result measure(DecodeContext& ctx, const std::vector<std::int32_t>& ids) {
    ctx.reset();
    Result r;
    r.logits.reserve(9);
    DecodeProfile profile;
    for (int step = 0; step <= 8; ++step) {
        const auto start = Clock::now();
        auto output = step ? ctx.decode(ids[step - 1], &profile) : ctx.prefill(ids, &profile);
        const auto ms = elapsed(start);
        r.logits.push_back(std::move(output));
        if (!step)
            r.prefill = ms;
        else {
            r.decode += ms / 8;
            r.attention_proj += (profile.qkv_ns + profile.output_ns) / 8e6;
            r.ffn += (profile.up_gate_ns + profile.down_ns) / 8e6;
            r.head += profile.head_ns / 8e6;
        }
    }
    return r;
}

void check(const Result& a, const Result& b) {
    for (std::size_t i = 0; i < a.logits.size(); ++i) {
        const auto& x = a.logits[i];
        const auto& y = b.logits[i];
        if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
            throw std::runtime_error("logits mismatch at step " + std::to_string(i));
    }
}

void report_errors(const DecoderPlan& fp, const DecoderPlan& quant, int vocab, bool greedy) {
    auto a = fp.create_context();
    auto b = quant.create_context();
    std::cout << "prompt,step,vocab,mae,rmse,max_abs,relative_l2,cosine,fp_top1,int8_top1\n";
    for (int length : {1, 4, 15, 32, 33}) {
        a.reset();
        b.reset();
        std::vector<std::int32_t> ids;
        for (int i = 0; i < length; ++i)
            ids.push_back((1 + 123 * i + 17 * i * i + (length == 32 ? 0 : length * 73)) % vocab);
        int next = 0;
        for (int step = 0; step <= 8; ++step) {
            const auto token = greedy ? next : ids[(step + length - 1) % length];
            const auto x = step ? a.decode(token) : a.prefill(ids);
            const auto y = step ? b.decode(token) : b.prefill(ids);
            if (x.shape() != y.shape() || x.numel() != static_cast<std::size_t>(vocab))
                throw std::runtime_error("logit shape mismatch");
            double abs_sum = 0, sq = 0, peak = 0, xx = 0, yy = 0, xy = 0;
            int top_x = 0, top_y = 0;
            for (int i = 0; i < vocab; ++i) {
                const double u = x.data<float>()[i], v = y.data<float>()[i];
                if (!std::isfinite(u) || !std::isfinite(v))
                    throw std::runtime_error("nonfinite logits");
                const double d = std::abs(u - v);
                abs_sum += d;
                sq += d * d;
                peak = std::max(peak, d);
                xx += u * u;
                yy += v * v;
                xy += u * v;
                if (u > x.data<float>()[top_x])
                    top_x = i;
                if (v > y.data<float>()[top_y])
                    top_y = i;
            }
            if (!xx || !yy)
                throw std::runtime_error("zero logit norm");
            next = top_x;
            std::cout << length << ',' << step << ',' << vocab << ',' << abs_sum / vocab << ','
                      << std::sqrt(sq / vocab) << ',' << peak << ',' << std::sqrt(sq / xx) << ','
                      << xy / std::sqrt(xx * yy) << ',' << top_x << ',' << top_y << '\n';
        }
    }
}

void pack_only(const std::string& path) {
    const auto source = mpfx::ModelWeights::load(path);
    const auto& c = source->config;
    std::vector<const Tensor*> matrices;
    for (int i = 0; i < c.layers; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + ".";
        for (auto name : {"self_attn.q_proj",
                          "self_attn.k_proj",
                          "self_attn.v_proj",
                          "self_attn.o_proj",
                          "mlp.up_proj",
                          "mlp.down_proj",
                          "mlp.gate_proj"})
            matrices.push_back(&source->get(prefix + name + ".weight"));
    }
    const auto& head = source->get(c.tied ? "model.embed_tokens.weight" : "lm_head.weight");
    std::cout << "trial,layout,head_ms,layers_ms,packed_bytes\n";
    for (int trial = -1; trial < 6; ++trial) {
        for (int slot : {0, 1}) {
            const bool panel = slot ^ ((trial + 2) % 2);
            const auto layout = panel ? WeightLayout::Panel64 : WeightLayout::RowMajor;
            std::vector<PackedMatMulRhs> packed;
            packed.reserve(matrices.size() + 1);
            const auto start = Clock::now();
            packed.emplace_back(head, c.tied, layout);
            const auto head_ms = elapsed(start);
            const auto layers_start = Clock::now();
            for (auto* matrix : matrices)
                packed.emplace_back(*matrix, false, layout);
            const auto layers_ms = elapsed(layers_start);
            std::size_t bytes = 0;
            for (const auto& weight : packed)
                bytes += weight.size_bytes();
            if (trial >= 0)
                std::cout << trial << ',' << (panel ? "panel64" : "row") << ',' << head_ms << ','
                          << layers_ms << ',' << bytes << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    // Run the same checkpoint on two builds and compare the raw FP32
    // outputs independently of model loading and projection timings.
    if ((argc == 4 || argc == 5) && std::string_view(argv[2]) == "--offline") {
        auto model = load_mpfx_decoder(argv[1], 41);
        if (!model.plan.int8_options())
            throw std::invalid_argument("expected MPFQ");
        if (argc == 5 && std::string_view(argv[4]) == "k4")
            model.plan.preinterleave_w8a8();
        auto ctx = model.plan.create_context();
        if (argc == 5) {
            const std::string_view mode(argv[4]);
            if (mode == "scalar")
                ctx.enable_w8a8(true, W8A8Kernel::Scalar);
            else if (mode == "avx2")
                ctx.enable_w8a8(true, W8A8Kernel::Avx2);
            else if (mode == "vnni")
                ctx.enable_w8a8(true, W8A8Kernel::AvxVnni);
            else if (mode == "auto" || mode == "k4")
                ctx.enable_w8a8();
            else
                throw std::invalid_argument("expected scalar|avx2|vnni|auto|k4");
            const auto selected = *ctx.w8a8_kernel();
            std::cerr << "W8A8: "
                      << (selected == W8A8Kernel::AvxVnni ? "avx-vnni"
                          : selected == W8A8Kernel::Avx2  ? "avx2"
                                                          : "scalar")
                      << '\n';
        }
        std::unique_ptr<std::FILE, decltype(&std::fclose)> dump(std::fopen(argv[3], "wbx"),
                                                                &std::fclose);
        if (!dump)
            throw std::runtime_error("expected a new writable logits path");
        std::cout << "threads,prompt,trial,prefill_ms,decode_ms,qkvo_ms,ffn_ms,head_ms\n";
        for (int threads : {1, 16}) {
            if (threads > 1)
                ctx.set_thread_pool(std::make_shared<ThreadPool>(threads, ThreadPolicy::Hybrid));
            for (int length : {8, 32, 33}) {
                std::vector<std::int32_t> ids;
                for (int i = 0; i < length; ++i)
                    ids.push_back((1 + 123 * i + 17 * i * i) % model.config.vocabulary);
                const auto ref = measure(ctx, ids);
                for (const auto& t : ref.logits)
                    if (std::fwrite(t.data(), 1, t.size_bytes(), dump.get()) != t.size_bytes())
                        throw std::runtime_error("logits write failed");
                for (int trial = 0; trial < 5; ++trial) {
                    const auto r = measure(ctx, ids);
                    check(ref, r);
                    std::cout << threads << ',' << length << ',' << trial << ',' << r.prefill << ','
                              << r.decode << ',' << r.attention_proj << ',' << r.ffn << ','
                              << r.head << '\n';
                }
            }
        }
        if (std::fclose(dump.release()))
            throw std::runtime_error("logits close failed");
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--pack-only") {
        pack_only(argv[1]);
        return 0;
    }
    const auto flag = argc == 3 ? std::string_view(argv[2]) : std::string_view{};
    const bool reverse = flag == "--reverse" || flag == "--int8-reverse";
    const bool greedy = flag == "--int8-greedy";
    const bool errors = greedy || flag == "--int8-errors";
    const bool quant = errors || flag == "--int8" || flag == "--int8-reverse";
    if (argc != 2 && !reverse && !quant)
        throw std::invalid_argument(
            "usage: tinyinfer_packing_bench model.mpf "
            "[--reverse|--pack-only|--int8|--int8-reverse|--int8-errors|--int8-greedy] OR "
            "model.mpfq --offline new_logits.bin [scalar|avx2|vnni|auto|k4]");
    const WeightLayout layouts[] = {quant ? WeightLayout::Panel64 : WeightLayout::RowMajor,
                                    quant ? WeightLayout::Int8Panel64 : WeightLayout::Panel64};
    std::optional<MpfxDecoder> models[2];
    double load_ms[2]{};
    for (int slot : {0, 1}) {
        const int id = slot ^ reverse;
        const auto start = Clock::now();
        models[id].emplace(load_mpfx_decoder(argv[1], errors ? 41 : 40, layouts[id]));
        load_ms[id] = elapsed(start);
    }
    if (!quant && models[0]->plan.packed_weight_bytes() != models[1]->plan.packed_weight_bytes())
        throw std::runtime_error("packed size mismatch");
    const auto& config = models[0]->config;
    if (errors) {
        // MPFX retains one input embedding, two norms per layer, and the final norm.
        const auto unquantized = sizeof(float) * config.hidden *
                                 (std::size_t(config.vocabulary) + 2 * config.layers + 1);
        std::cerr << "layers=" << config.layers << " embedding_and_norm_bytes=" << unquantized
                  << " fp_weight_bytes=" << unquantized + models[0]->plan.packed_weight_bytes()
                  << " int8_weight_bytes=" << unquantized + models[1]->plan.packed_weight_bytes()
                  << '\n';
        report_errors(models[0]->plan, models[1]->plan, config.vocabulary, greedy);
        return 0;
    }
    std::vector<std::int32_t> ids;
    for (int i = 0; i < 32; ++i)
        ids.push_back((1 + 123 * i + 17 * i * i) % config.vocabulary);
    auto baseline = models[0]->plan.create_context();
    auto panels = models[1]->plan.create_context();
    const auto serial = measure(baseline, ids);
    const auto candidate = quant ? measure(panels, ids) : serial;
    std::cout << "threads,trial,layout,load_ms,packed_bytes,prefill_ms,decode_ms,qkvo_ms,ffn_ms,"
                 "head_ms,effective_GB_s\n";
    for (int threads : {1, 16}) {
        std::shared_ptr<ThreadPool> pool;
        if (threads > 1)
            pool = std::make_shared<ThreadPool>(threads, ThreadPolicy::Hybrid);
        baseline.set_thread_pool(pool);
        panels.set_thread_pool(pool);
        for (int trial = -1; trial < 6; ++trial) {
            for (int slot : {0, 1}) {
                const int id = slot ^ ((trial + 2) % 2) ^ reverse;
                const auto r = measure(id ? panels : baseline, ids);
                check(id ? candidate : serial, r);
                if (trial < 0)
                    continue;
                const auto projection_ms = r.attention_proj + r.ffn + r.head;
                const auto bytes = models[id]->plan.packed_weight_bytes();
                const char* label = quant ? (id ? "int8" : "panel64") : (id ? "panel64" : "row");
                std::cout << threads << ',' << trial << ',' << label << ',' << load_ms[id] << ','
                          << bytes << ',' << r.prefill << ',' << r.decode << ',' << r.attention_proj
                          << ',' << r.ffn << ',' << r.head << ',' << bytes / (projection_ms * 1e6)
                          << '\n';
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
