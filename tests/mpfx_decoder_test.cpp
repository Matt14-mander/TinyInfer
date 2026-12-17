#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <cmath>
#include <cstring>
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
void fixture(bool tied, float scale = 1.f, bool dense = false) {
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
        if (dense && values.empty()) {
            for (std::size_t j = 0; j < n; ++j)
                values.push_back((static_cast<int>((j + name.size()) % 11) - 5) / 16.f);
        }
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

void offline_roundtrip(bool tied) {
    using namespace tinyinfer::cpu;
    fixture(tied, 1.f, true);
    const std::string file = std::string(path) + "q";
    rejects<std::invalid_argument>([&] { export_int8_mpfx(path, file, {0, false}); });
    for (std::size_t group : {32, 64, 128}) {
        for (bool mixed : {false, true}) {
            const Int8Options options{group, mixed};
            auto online = load_mpfx_decoder(path, 3, WeightLayout::Int8Panel64, options);
            export_int8_mpfx(path, file, options);
            rejects<std::runtime_error>([&] { export_int8_mpfx(path, file, options); });
            auto offline = load_mpfx_decoder(file, 3);
            const auto actual = offline.plan.int8_options();
            if (!actual || actual->group_size != group || actual->fp32_head != mixed ||
                offline.config.tied != tied || offline.config.context != 4 ||
                offline.plan.packed_weight_bytes() != online.plan.packed_weight_bytes())
                throw std::runtime_error("wrong MPFQ metadata or storage");
            rejects<std::invalid_argument>([&] { load_mpfx_decoder(file, 0); });
            rejects<std::invalid_argument>([&] { load_mpfx_decoder(file, 5); });
            rejects<std::runtime_error>([&] { load_mpfx_decoder(file, 3, WeightLayout::Int8Panel64); });
            auto a = online.plan.create_context();
            auto b = offline.plan.create_context();
            // The plan owns its buffers even after the file is closed.
            auto equal = [](const tinyinfer::Tensor& x, const tinyinfer::Tensor& y) {
                if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
                    throw std::runtime_error("offline logits mismatch");
            };
            equal(a.prefill({0, 1}), b.prefill({0, 1}));
            equal(a.decode(2), b.decode(2));
            rejects<std::length_error>([&] { b.decode(0); });
            rejects<std::logic_error>([&] { b.enable_w8a8(); });
            a.reset();
            b.reset();
            a.enable_w8a8();
            b.enable_w8a8();
            DecodeProfile profile;
            equal(a.prefill({0, 1}), b.prefill({0, 1}, &profile));
            if (profile.activation_quantizations != (mixed ? 4u : 5u))
                throw std::runtime_error("incorrect W8A8 sharing or LM head selection");
            auto check_quantize_time = [&] {
                const auto projections = profile.qkv_ns + profile.output_ns + profile.up_gate_ns +
                                         profile.down_ns + profile.head_ns;
                auto accounted = profile.quantize_ns;
                for (auto ns : profile.projection_ns) accounted += ns;
                if (accounted > projections)
                    throw std::runtime_error("quantization time exceeds projection time");
                if (mixed && profile.projection_ns[static_cast<std::size_t>(Projection::Head)])
                    throw std::runtime_error("FP32 head counted as integer projection");
            };
            check_quantize_time();
            equal(a.decode(2), b.decode(2, &profile));
            check_quantize_time();
            auto prepared = load_mpfx_decoder(file, 3);
            prepared.plan.preinterleave_w8a8();
            auto k4 = prepared.plan.create_context();
            a.reset();
            equal(a.prefill({0, 1}), k4.prefill({0, 1}));
            equal(a.decode(2), k4.decode(2));
            b.reset();
            b.enable_w8a8(false);
            auto baseline = offline.plan.create_context();
            profile.quantize_ns = 42;
            profile.projection_ns.fill(42);
            equal(b.prefill({0, 1}, &profile), baseline.prefill({0, 1}));
            for (auto ns : profile.projection_ns)
                if (ns) throw std::runtime_error("stale integer projection profile");
            if (profile.activation_quantizations || profile.quantize_ns)
                throw std::runtime_error("stale activation profile after disabling W8A8");
            if (!mixed && group == 128) {
                std::ifstream input(file, std::ios::binary);
                const std::string original((std::istreambuf_iterator<char>(input)), {});
                input.close();
                auto malformed = [&](std::string bytes) {
                    std::ofstream(file, std::ios::binary | std::ios::trunc).write(bytes.data(), bytes.size());
                    rejects<std::exception>([&] { load_mpfx_decoder(file); });
                };
                malformed(original.substr(0, 12));
                malformed(original.substr(0, original.size()-1));
                malformed(original + "x");
                for (int offset : {7, 8, 48, 52, 88, 94}) {
                    auto bytes = original;
                    bytes[offset] ^= 0x40;
                    malformed(bytes);
                }
                auto bytes = original;
                bytes.back() ^= 1;
                malformed(bytes);
            }
            std::filesystem::remove(file);
        }
    }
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
        for (std::size_t group : {32, 64, 128}) {
            auto mixed = load_mpfx_decoder(path, 2, tinyinfer::cpu::WeightLayout::Int8Panel64,
                                           {group, true});
            auto exact = mixed.plan.create_context();
            // The zero residual branches isolate the head. Both tied and
            // untied orientations must match the FP32 model exactly.
            check(exact.prefill({0}), tied ? std::vector<float>{1, 0, 3} : std::vector<float>{5, 6, 7});
            check(exact.decode(1), tied ? std::vector<float>{0, 2, 8} : std::vector<float>{16, 18, 20});
            // K=2, N=3: FP32 uses 24 bytes, INT8 uses 6 + 12.
            if (mixed.plan.packed_weight_bytes() != int8.plan.packed_weight_bytes() + 6)
                throw std::runtime_error("mixed head storage mismatch");
        }
        rejects<std::invalid_argument>([&] {
            load_mpfx_decoder(path, 2, tinyinfer::cpu::WeightLayout::Int8Panel64, {0, true});
        });
        const std::vector<float> expected = tied ? std::vector<float>{1, 0, 3, 0, 2, 8}
                                                 : std::vector<float>{5, 6, 7, 16, 18, 20};
        for (std::size_t i = 0; i < 3; ++i) {
            if (!(std::abs(pref.at(i) - expected[i]) < 0.05f &&
                  std::abs(dec.at(i) - expected[i + 3]) < 0.05f))
                throw std::runtime_error("INT8 MPFX logits outside quantization tolerance");
        }
        rejects<std::length_error>([&]{ ctx.decode(1); });
        offline_roundtrip(tied);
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
