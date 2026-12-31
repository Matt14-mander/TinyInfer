#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace mpfx_test {
template <class T> void write(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

// Zero residual branches isolate embedding lookup, final RMS and head orientation.
inline void fixture(const char* path,
                    bool tied,
                    float scale = 1.f,
                    bool dense = false,
                    bool wide = false,
                    int wide_vocab = 128,
                    int context = 4,
                    bool qkv_bias = false) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(qkv_bias ? "MPFX0002" : "MPFX0001", 8);
    const int layers = wide ? 2 : 1;
    const int h = wide ? 128 : 2, f = wide ? 192 : 3, vocab = wide ? wide_vocab : 3;
    const int heads = wide ? 2 : 1;
    for (std::int32_t n : {layers, h, f, heads, 1, vocab, context, 2})
        write(out, n);
    write(out, 0.5f);
    write(out, 100.f);
    write<std::uint32_t>(out, tied);
    if (qkv_bias)
        write<std::int32_t>(out, 1);
    write<std::uint32_t>(out, (qkv_bias ? 12 : 9) * layers + (tied ? 2 : 3));
    auto tensor = [&](const std::string& name,
                      std::initializer_list<int> shape,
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
        for (float value : values)
            write(out, value);
    };
    if (wide) {
        tensor("model.embed_tokens.weight", {vocab, h});
        tensor("model.norm.weight", {h});
        if (!tied)
            tensor("lm_head.weight", {h, vocab});
    } else {
        tensor("model.embed_tokens.weight", {3, 2}, {1, 0, 0, 1, 3, 4});
        tensor("model.norm.weight", {2}, {scale, 2});
        if (!tied)
            tensor("lm_head.weight", {2, 3}, {5, 6, 7, 8, 9, 10});
    }
    for (int layer = 0; layer < layers; ++layer) {
        const std::string p = "model.layers." + std::to_string(layer) + ".";
        tensor(p + "input_layernorm.weight", {h}, {1, 1});
        tensor(p + "post_attention_layernorm.weight", {h}, {1, 1});
        tensor(p + "self_attn.q_proj.weight", {h, h});
        if (qkv_bias && !wide)
            tensor(p + "self_attn.o_proj.weight", {h, h}, {1, 0, 0, 1});
        else
            tensor(p + "self_attn.o_proj.weight", {h, h});
        if (qkv_bias) {
            tensor(p + "self_attn.q_proj.bias", {h}, {1, -1});
            tensor(p + "self_attn.k_proj.bias", {h / heads}, {-1, 1});
            tensor(p + "self_attn.v_proj.bias", {h / heads}, {0, 1});
        }
        for (auto proj : {"k", "v"})
            tensor(p + "self_attn." + proj + "_proj.weight", {h, h / heads});
        tensor(p + "mlp.gate_proj.weight", {h, f});
        tensor(p + "mlp.up_proj.weight", {h, f});
        tensor(p + "mlp.down_proj.weight", {f, h});
    }
}

} // namespace mpfx_test
