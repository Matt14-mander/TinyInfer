#include "tinyinfer/backend/cpu/mpfx_decoder.h"

namespace tinyinfer::cpu {

MpfxDecoder load_mpfx_decoder(const std::string& path, std::optional<std::int64_t> capacity,
                              WeightLayout layout, Int8Options int8, Int4Overrides int4) {
    auto model = mpfx::ModelWeights::load(path);
    const auto& c = model->config;
    const auto limit = capacity.value_or(c.context);
    if (limit <= 0 || limit > c.context)
        throw std::invalid_argument("decoder capacity outside MPFX context range");

    Graph graph;
    auto bind = [&](const std::string& target, const std::string& source) {
        graph.add_constant(target, std::move(model->tensors.at(source)));
    };
    if (c.tied) {
        // Share embedding storage until DecoderPlan packs its transposed LM head.
        auto head = model->get("model.embed_tokens.weight").view({c.vocabulary, c.hidden});
        head.transpose(0, 1);
        graph.add_constant("lm_head", std::move(head));
    } else {
        bind("lm_head", "lm_head.weight");
    }
    bind("embedding", "model.embed_tokens.weight");
    bind("final_norm_scale", "model.norm.weight");
    for (int i = 0; i < c.layers; ++i) {
        const auto dst = "layers." + std::to_string(i) + ".";
        const auto src = "model." + dst;
        bind(dst + "attention_norm_scale", src + "input_layernorm.weight");
        bind(dst + "ffn_norm_scale", src + "post_attention_layernorm.weight");
        bind(dst + "query_weight", src + "self_attn.q_proj.weight");
        bind(dst + "key_weight", src + "self_attn.k_proj.weight");
        bind(dst + "value_weight", src + "self_attn.v_proj.weight");
        bind(dst + "out_weight", src + "self_attn.o_proj.weight");
        bind(dst + "gate_weight", src + "mlp.gate_proj.weight");
        bind(dst + "up_weight", src + "mlp.up_proj.weight");
        bind(dst + "down_weight", src + "mlp.down_proj.weight");
    }
    return {c, DecoderPlan::llama(graph, {c.heads, c.layers, c.kv_heads},
                                  {limit, c.rms_epsilon, c.rope_theta, layout, int8, int4})};
}

}  // namespace tinyinfer::cpu
