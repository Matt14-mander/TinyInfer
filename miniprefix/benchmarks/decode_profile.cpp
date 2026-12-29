#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace tinyinfer::cpu;

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4)
        throw std::invalid_argument(
            "usage: miniprefix_decode_profile model.mpf samples.txt [logits.bin]");
    std::ofstream dump;
    if (argc == 4) {
        dump.exceptions(std::ios::failbit | std::ios::badbit);
        dump.open(argv[3], std::ios::binary);
    }
    std::ifstream file(argv[2]);
    std::vector<std::int32_t> tokens;
    for (std::string line; std::getline(file, line) && tokens.size() < 64;) {
        std::istringstream in(line);
        std::string kind, name;
        if (in >> kind >> name && kind == "text")
            for (std::int32_t token; in >> token;)
                tokens.push_back(token);
    }
    if (tokens.size() < 64)
        throw std::invalid_argument("short samples");
    auto model = load_mpfx_decoder(argv[1], 96, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    auto pool = std::make_shared<ThreadPool>(4);
    auto scheduler = std::make_shared<ProjectionScheduler>(pool);
    std::cout << "batch,joint,step,layer,embedding,norm,qkv,rope,attention,output,up_gate,"
                 "activation,down,"
                 "residual,head,validate,quantize,joint_qkv,joint_up_gate,q,k,v,o,up,gate,d,lm,"
                 "tq,tk,tv,to,tup,tgate,td,tlm\n";
    for (int n : {1, 2, 4, 8, 16}) {
        std::vector<std::unique_ptr<DecodeContext>> contexts;
        std::vector<DecodeBatchRow> rows;
        DecodeBatchWorkspace workspace;
        for (int i = 0; i < n; ++i) {
            contexts.emplace_back(new DecodeContext(model.plan.create_context()));
            auto& ctx = *contexts.back();
            ctx.set_thread_pool(pool);
            ctx.set_projection_scheduler(scheduler);
            rows.push_back({&ctx, 0});
        }
        for (bool joint : {true, false}) {
            for (int i = 0; i < n; ++i) {
                auto& ctx = *contexts[i];
                ctx.reset();
                ctx.enable_joint_decode(joint);
                ctx.prefill({tokens.begin() + i, tokens.begin() + i + 16});
            }
            for (int step = 0; step < 10; ++step) {
                for (int i = 0; i < n; ++i)
                    rows[i].token = tokens[16 + i + step];
                DecodeBatchProfile trace;
                const auto* logits = workspace.decode(rows, &trace);
                if (dump.is_open())
                    dump.write(reinterpret_cast<const char*>(logits),
                               n * model.plan.vocabulary_size() * sizeof(float));
                if (step < 2)
                    continue;
                auto emit = [&](int layer, const DecodeProfile& p) {
                    std::cout << n << ',' << joint << ',' << step << ',' << layer;
                    for (auto t : {p.embedding_ns,
                                   p.norm_ns,
                                   p.qkv_ns,
                                   p.rope_ns,
                                   p.attention_ns,
                                   p.output_ns,
                                   p.up_gate_ns,
                                   p.activation_ns,
                                   p.down_ns,
                                   p.residual_ns,
                                   p.head_ns,
                                   p.validate_ns,
                                   p.quantize_ns,
                                   p.joint_qkv_ns,
                                   p.joint_up_gate_ns})
                        std::cout << ',' << t;
                    for (auto t : p.projection_ns)
                        std::cout << ',' << t;
                    for (auto t : trace.teams)
                        std::cout << ',' << t;
                    std::cout << '\n';
                };
                emit(-1, trace.outer);
                for (std::size_t i = 0; i < trace.layers.size(); ++i)
                    emit(static_cast<int>(i), trace.layers[i]);
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
