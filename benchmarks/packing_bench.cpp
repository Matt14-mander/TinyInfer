#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <chrono>
#include <cstring>
#include <iostream>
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
        if (!step) r.prefill = ms;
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

void pack_only(const std::string& path) {
    const auto source = mpfx::ModelWeights::load(path);
    const auto& c = source->config;
    std::vector<const Tensor*> matrices;
    for (int i = 0; i < c.layers; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + ".";
        for (auto name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                          "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj", "mlp.gate_proj"})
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
            for (auto* matrix : matrices) packed.emplace_back(*matrix, false, layout);
            const auto layers_ms = elapsed(layers_start);
            std::size_t bytes = 0;
            for (const auto& weight : packed) bytes += weight.size_bytes();
            if (trial >= 0)
                std::cout << trial << ',' << (panel ? "panel64" : "row") << ','
                          << head_ms << ',' << layers_ms << ',' << bytes << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[2]) == "--pack-only") {
        pack_only(argv[1]);
        return 0;
    }
    const bool reverse = argc == 3 && std::string_view(argv[2]) == "--reverse";
    if (argc != 2 && !reverse)
        throw std::invalid_argument("usage: tinyinfer_packing_bench model.mpf [--reverse|--pack-only]");
    std::optional<MpfxDecoder> models[2];
    double load_ms[2]{};
    for (int slot : {0, 1}) {
        const int id = slot ^ reverse;
        const auto start = Clock::now();
        models[id].emplace(load_mpfx_decoder(argv[1], 40, id ? WeightLayout::Panel64 : WeightLayout::RowMajor));
        load_ms[id] = elapsed(start);
    }
    const auto bytes = models[0]->plan.packed_weight_bytes();
    if (bytes != models[1]->plan.packed_weight_bytes()) throw std::runtime_error("packed size mismatch");
    const auto& config = models[0]->config;
    std::vector<std::int32_t> ids;
    for (int i = 0; i < 32; ++i) ids.push_back((1 + 123*i + 17*i*i) % config.vocabulary);
    auto baseline = models[0]->plan.create_context();
    auto panels = models[1]->plan.create_context();
    const auto serial = measure(baseline, ids);
    std::cout << "threads,trial,layout,load_ms,packed_bytes,prefill_ms,decode_ms,qkvo_ms,ffn_ms,head_ms,effective_GB_s\n";
    for (int threads : {1, 16}) {
        std::shared_ptr<ThreadPool> pool;
        if (threads > 1) pool = std::make_shared<ThreadPool>(threads, ThreadPolicy::Hybrid);
        baseline.set_thread_pool(pool);
        panels.set_thread_pool(pool);
        for (int trial = -1; trial < 6; ++trial) {
            for (int slot : {0, 1}) {
                const int id = slot ^ ((trial + 2) % 2) ^ reverse;
                const auto r = measure(id ? panels : baseline, ids);
                check(serial, r);
                if (trial < 0) continue;
                const auto projection_ms = r.attention_proj + r.ffn + r.head;
                std::cout << threads << ',' << trial << ',' << (id ? "panel64" : "row") << ','
                          << load_ms[id] << ',' << bytes << ',' << r.prefill << ',' << r.decode << ','
                          << r.attention_proj << ',' << r.ffn << ',' << r.head << ','
                          << bytes / (projection_ms * 1e6) << '\n';
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
