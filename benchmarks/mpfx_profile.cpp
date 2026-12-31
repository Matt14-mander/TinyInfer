#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int32_t>;

enum class Mode { Profile, Gemv, Prefill, Short };

void run(const tinyinfer::cpu::DecoderPlan& plan, int vocab, int prompt, int trial, Mode mode) {
    const bool compare = mode != Mode::Profile;
    auto plain = plan.create_context();
    plain.enable_gemv(mode != Mode::Gemv);
    plain.enable_prefill_gemm(mode != Mode::Prefill);
    plain.enable_short_prefill(mode != Mode::Short);
    auto measured = plan.create_context();
    Tokens tokens;
    for (int i = 0; i < prompt + 8; ++i)
        tokens.push_back((1 + 123 * i + 17 * i * i) % vocab);
    const Tokens ids(tokens.begin(), tokens.begin() + prompt);
    for (int step = 0; step <= 8; ++step) {
        tinyinfer::cpu::DecodeProfile p, baseline;
        tinyinfer::Tensor a, b;
        auto call = [&](auto& context, auto& output, tinyinfer::cpu::DecodeProfile* profile) {
            const auto start = Clock::now();
            output = step ? context.decode(tokens[prompt + step - 1], profile)
                          : context.prefill(ids, profile);
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                .count();
        };
        std::int64_t off, on;
        if (trial % 2 == 0) {
            off = call(plain, a, compare ? &baseline : nullptr);
            on = call(measured, b, &p);
        } else {
            on = call(measured, b, &p);
            off = call(plain, a, compare ? &baseline : nullptr);
        }
        if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()) != 0)
            throw std::runtime_error("paired logits differ");
        if (trial < 0)
            continue;
        if (compare) {
            std::cout << prompt << ',' << trial << ',' << step << ',' << off << ',' << on << ','
                      << baseline.up_gate_ns + baseline.down_ns << ',' << p.up_gate_ns + p.down_ns;
            if (mode == Mode::Prefill || mode == Mode::Short)
                std::cout << ',' << baseline.qkv_ns + baseline.output_ns << ','
                          << p.qkv_ns + p.output_ns << '\n';
            else
                std::cout << ',' << baseline.head_ns << ',' << p.head_ns << '\n';
            continue;
        }
        std::cout << prompt << ',' << trial << ',' << step << ',' << off << ',' << on << ','
                  << p.chunks << ',' << p.layer_batches << ',' << p.embedding_ns << ',' << p.norm_ns
                  << ',' << p.qkv_ns << ',' << p.rope_ns << ',' << p.attention_ns << ','
                  << p.softmax_ns << ',' << p.output_ns << ',' << p.residual_ns << ','
                  << p.up_gate_ns << ',' << p.activation_ns << ',' << p.down_ns << ','
                  << p.logits_alloc_ns << ',' << p.head_ns << ',' << p.validate_ns << '\n';
    }
}
} // namespace

int main(int argc, char** argv) try {
    Mode mode = Mode::Profile;
    if (argc == 3 && std::string_view(argv[2]) == "--compare-gemv")
        mode = Mode::Gemv;
    else if (argc == 3 && std::string_view(argv[2]) == "--compare-prefill")
        mode = Mode::Prefill;
    else if (argc == 3 && std::string_view(argv[2]) == "--compare-short")
        mode = Mode::Short;
    else if (argc != 2)
        throw std::invalid_argument("usage: tinyinfer_mpfx_profile model.mpf "
                                    "[--compare-gemv|--compare-prefill|--compare-short]");
    auto model = tinyinfer::cpu::load_mpfx_decoder(argv[1], 72);
    if (mode == Mode::Prefill || mode == Mode::Short)
        std::cout << "prompt,trial,step,old_ns,new_ns,ffn_old_ns,ffn_new_ns,attn_proj_old_ns,attn_"
                     "proj_new_ns\n";
    else if (mode == Mode::Gemv)
        std::cout
            << "prompt,trial,step,gemm_ns,gemv_ns,ffn_old_ns,ffn_new_ns,head_old_ns,head_new_ns\n";
    else
        std::cout
            << "prompt,trial,step,off_ns,on_ns,chunks,layer_batches,embedding_ns,norm_ns,qkv_ns,"
               "rope_ns,attention_ns,softmax_ns,output_ns,residual_ns,up_gate_ns,activation_ns,"
               "down_ns,logits_alloc_ns,head_ns,validate_ns\n";
    const Tokens prompts = mode == Mode::Short ? Tokens{2, 3, 4, 36} : Tokens{1, 15, 64};
    for (int prompt : prompts)
        for (int trial = -1; trial < 4; ++trial)
            run(model.plan, model.config.vocabulary, prompt, trial, mode);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
