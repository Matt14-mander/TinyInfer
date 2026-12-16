#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

namespace {
constexpr char path[] = "tinyinfer_decoder_fixture.mpf";

template<class T>
void write(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

// Zero residual branches isolate embedding lookup, final RMS and head orientation.
void fixture(bool tied, float scale = 1.f) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("MPFX0001", 8);
    for (std::int32_t n : {1, 2, 3, 1, 1, 3, 4, 2}) write(out, n);
    write(out, 0.5f);
    write(out, 100.f);
    write<std::uint32_t>(out, tied);
    write<std::uint32_t>(out, tied ? 11 : 12);
    auto tensor = [&](const std::string& name, std::initializer_list<int> shape,
                      std::vector<float> values = {}) {
        write<std::uint32_t>(out, static_cast<std::uint32_t>(name.size()));
        out.write(name.data(), name.size());
        write<std::uint32_t>(out, static_cast<std::uint32_t>(shape.size()));
        std::size_t n = 1;
        for (auto dim : shape) {
            write<std::int32_t>(out, dim);
            n *= dim;
        }
        write<std::uint64_t>(out, n * sizeof(float));
        values.resize(n);
        for (float value : values) write(out, value);
    };
    tensor("model.embed_tokens.weight", {3, 2}, {1, 0, 0, 1, 3, 4});
    tensor("model.norm.weight", {2}, {scale, 2});
    if (!tied) tensor("lm_head.weight", {2, 3}, {5, 6, 7, 8, 9, 10});
    const std::string p = "model.layers.0.";
    tensor(p + "input_layernorm.weight", {2}, {1, 1});
    tensor(p + "post_attention_layernorm.weight", {2}, {1, 1});
    for (auto proj : {"q", "k", "v", "o"}) tensor(p + "self_attn." + proj + "_proj.weight", {2, 2});
    tensor(p + "mlp.gate_proj.weight", {2, 3});
    tensor(p + "mlp.up_proj.weight", {2, 3});
    tensor(p + "mlp.down_proj.weight", {3, 2});
}

template<class Error, class F>
void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("missing MPFX error");
}

void check(const tinyinfer::Tensor& result, std::vector<float> expected) {
    if (result.numel() != expected.size()) throw std::runtime_error("wrong vocabulary");
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(result.at(i) - expected[i]) < 1e-5f)) throw std::runtime_error("wrong logits");
}
}  // namespace

int main() try {
    using tinyinfer::cpu::load_mpfx_decoder;
    for (bool tied : {true, false}) {
        fixture(tied);
        auto model = load_mpfx_decoder(path, 2);
        if (model.config.tied != tied || model.config.context != 4 || model.config.eos != 2)
            throw std::runtime_error("wrong MPFX metadata");
        auto ctx = model.plan.create_context();
        check(ctx.prefill({0}), tied ? std::vector<float>{1, 0, 3} : std::vector<float>{5, 6, 7});
        check(ctx.decode(1), tied ? std::vector<float>{0, 2, 8} : std::vector<float>{16, 18, 20});
        auto int8 = load_mpfx_decoder(path, 2, tinyinfer::cpu::WeightLayout::Int8Panel64);
        auto quant = int8.plan.create_context();
        const auto pref = quant.prefill({0});
        const auto dec = quant.decode(1);
        const std::vector<float> expected = tied ? std::vector<float>{1, 0, 3, 0, 2, 8}
                                                 : std::vector<float>{5, 6, 7, 16, 18, 20};
        for (std::size_t i = 0; i < 3; ++i) {
            if (!(std::abs(pref.at(i) - expected[i]) < 0.05f &&
                  std::abs(dec.at(i) - expected[i + 3]) < 0.05f))
                throw std::runtime_error("INT8 MPFX logits outside quantization tolerance");
        }
        rejects<std::length_error>([&]{ ctx.decode(1); });
    }
    rejects<std::invalid_argument>([]{ load_mpfx_decoder(path, 0); });
    rejects<std::invalid_argument>([]{ load_mpfx_decoder(path, 5); });
    std::ofstream(path, std::ios::binary | std::ios::app).put('!');
    rejects<std::runtime_error>([]{ load_mpfx_decoder(path); });
    std::filesystem::resize_file(path, 60);
    rejects<std::runtime_error>([]{ load_mpfx_decoder(path); });
    fixture(true, std::numeric_limits<float>::infinity());
    rejects<std::runtime_error>([]{ load_mpfx_decoder(path); });
    std::filesystem::remove(path);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
