// W8A8 G64 GEMM probes. Keep the inference path and its timers unchanged.
#include "miniprefix/quantized_cpu_runner.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

using namespace tinyinfer;
using namespace tinyinfer::cpu;
using namespace miniprefix;
namespace {
using Clock = std::chrono::steady_clock;
using Rows = std::vector<std::vector<float>>;
using Pool = std::shared_ptr<ThreadPool>;
constexpr int teams[]{1, 2, 4, 8};
struct Variant {
    W8A8Tile tile;
    const char* name;
};
constexpr Variant variants[] = {{W8A8Tile::Baseline, "baseline"},
                                {W8A8Tile::Rows4, "r4"},
                                {W8A8Tile::Rows5, "r5"},
                                {W8A8Tile::Rows6, "r6"},
                                {W8A8Tile::Auto, "auto"}};

struct Stage {
    const char* name;
    int k;
    std::vector<int> widths;
    std::vector<Projection> projections;
};

std::vector<Stage> stages(const mpfx::ModelConfig& c) {
    const int h = c.hidden, v = c.kv_width(), f = c.intermediate;
    using P = Projection;
    return {{"qkv", h, {h, v, v}, {P::Query, P::Key, P::Value}},
            {"o", h, {h}, {P::Output}},
            {"gate_up", h, {f, f}, {P::Up, P::Gate}},
            {"down", f, {h}, {P::Down}},
            {"head", h, {c.vocabulary}, {P::Head}}};
}

template <class F> long long elapsed(F fn) {
    const auto t = Clock::now();
    fn();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}

void record(const char* mode,
            const Stage& stage,
            int rows,
            int batch,
            int layers,
            ThreadPool& pool,
            int trial,
            long long ns,
            long long total = 0,
            int tokens = 0) {
    std::ostringstream widths, active;
    for (int n : stage.widths) {
        const auto tiles = (n + 63) / 64;
        // Production uses the fixed pool heuristic, the isolated sweep
        // explicitly requests the full team for every component.
        const auto team = batch
                              ? projection_threads(pool, rows, std::size_t(stage.k) * n * 4, tiles)
                              : std::min(pool.size(), std::size_t(tiles));
        if (widths.tellp() > 0) {
            widths << '+';
            active << '+';
        }
        widths << n;
        active << team;
    }
    std::cout << mode << ',' << stage.name << ',' << rows << ',' << batch << ',' << layers << ','
              << stage.k << ',' << widths.str() << ',' << pool.size() << ',' << active.str() << ','
              << trial << ',' << ns << ',' << total << ',' << tokens << ",1\n";
}

#if defined(_M_X64) || defined(__x86_64__)
// Evict only this benchmark's packed weights and scales outside the timer.
// Include the final cache line even for unaligned storage.
void evict(const void* ptr, std::size_t bytes) {
    auto* p = static_cast<const unsigned char*>(ptr);
    for (std::size_t i = 0; i < bytes; i += 64)
        _mm_clflush(p + i);
    _mm_clflush(p + bytes - 1);
}

void micro(const char* path, int repeats, const std::vector<Pool>& pools, bool tiles) {
    auto model = mpfx::ModelWeights::load(path);
    const auto& c = model->config;
    const char* names[]{"self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.o_proj",
                        "mlp.up_proj",
                        "mlp.gate_proj",
                        "mlp.down_proj"};
    for (const auto& stage : stages(c)) {
        std::vector<PackedMatMulRhs> weights;
        const bool head = stage.projections.front() == Projection::Head;
        if (tiles && stage.projections.front() != Projection::Up &&
            stage.projections.front() != Projection::Down)
            continue;
        for (auto p : stage.projections) {
            const auto key =
                head ? std::string(c.tied ? "model.embed_tokens.weight" : "lm_head.weight")
                     : std::string("model.layers.0.") + names[static_cast<std::size_t>(p)] +
                           ".weight";
            weights.emplace_back(model->get(key), head && c.tied, WeightLayout::Int8Panel64, 64);
            auto& w = weights.back();
            if (w.inner() != std::size_t(stage.k) ||
                w.columns() != std::size_t(stage.widths[weights.size() - 1]))
                throw std::runtime_error("unexpected MPFX shape");
            w.preinterleave_w8a8();
        }
        for (int m : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}) {
            if (head && m > 32)
                break;
            if (tiles && m < 8)
                continue;
            Tensor x({m, stage.k});
            for (std::size_t i = 0; i < x.numel(); ++i)
                x.data_f32()[i] = float(int((i * 37) % 263) - 131) / 53.f;
            W8A8Workspace ws(m, stage.k, 64);
            ws.quantize(x);
            std::vector<Tensor> out, ref;
            for (auto n : stage.widths) {
                out.emplace_back(Shape{m, n});
                ref.emplace_back(Shape{m, n});
                ws.project(weights[ref.size() - 1], ref.back());
            }
            for (int trial = 0; trial < repeats; ++trial) {
                for (std::size_t j = 0; j < pools.size(); ++j) {
                    auto& pool = *pools[(j + trial) % pools.size()];
                    auto tile = W8A8Tile::Baseline;
                    auto run = [&] {
                        for (std::size_t i = 0; i < weights.size(); ++i)
                            ws.project(weights[i], out[i], &pool, pool.size(), tile);
                    };
                    for (int arm = 0; arm < (tiles ? 4 : 2); ++arm) {
                        const auto variant = variants[(arm + trial) % 4];
                        if (tiles)
                            tile = variant.tile;
                        const bool cold = !tiles && (arm + trial) % 2;
                        if (cold) {
                            for (const auto& w : weights) {
                                evict(w.int8_data(), w.inner() * w.columns());
                                evict(w.scales(),
                                      ((w.inner() + 63) / 64) * w.columns() * sizeof(float));
                            }
                            _mm_mfence();
                        } else
                            run();
                        auto ns = elapsed(run);
                        for (std::size_t i = 0; i < out.size(); ++i)
                            if (std::memcmp(out[i].data(), ref[i].data(), ref[i].size_bytes()))
                                throw std::runtime_error("projection mismatch");
                        record(tiles  ? variant.name
                               : cold ? "flushed"
                                      : "reuse",
                               stage,
                               m,
                               0,
                               1,
                               pool,
                               trial,
                               ns);
                    }
                }
            }
            std::cout.flush();
        }
    }
}
#endif

void check(const Rows& actual, const Rows& reference) {
    if (actual.size() != reference.size())
        throw std::runtime_error("batch size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (actual[i].size() != reference[i].size() ||
            std::memcmp(actual[i].data(), reference[i].data(), actual[i].size() * sizeof(float)))
            throw std::runtime_error("logits mismatch");
}

// Dispatch tracing touches every worker. Keep it out of the timed sweep.
void dispatch_case(const MpfxDecoder& model,
                   const std::shared_ptr<ProjectionScheduler>& scheduler,
                   const std::vector<BatchInput>& inputs,
                   const std::vector<DecodeInput>& next,
                   const Rows& first,
                   const Rows& second,
                   int trial) {
    struct Arm {
        const char* name;
        PrefillDispatch dispatch;
        W8A8Tile tile;
    };
    using D = PrefillDispatch;
    using T = W8A8Tile;
    constexpr Arm arms[] = {{"separate", D::Separate, T::Auto},
                            {"joint", D::Joint, T::Auto},
                            {"balanced", D::Balanced, T::Auto},
                            {"mixed", D::Separate, T::Mixed},
                            {"balanced_mixed", D::Balanced, T::Mixed}};
    auto& pool = *scheduler->pool();
    const auto batch = static_cast<int>(inputs.size());
    const auto length = static_cast<int>(inputs.front().tokens.size());
    const int count = batch * length == 256 ? 5 : 3;
    for (int a = 0; a < count; ++a) {
        const auto& arm = arms[(a + trial + count) % count];
        auto trace = std::make_shared<DecodeBatchProfile>();
        auto runner = make_paged_quantized_cpu_runner(model,
                                                      scheduler,
                                                      {16, batch * 9, 0},
                                                      default_allocator(),
                                                      trace,
                                                      {},
                                                      true,
                                                      true,
                                                      arm.tile,
                                                      arm.dispatch);
        for (auto& input : inputs)
            runner->create(input.id);
        std::optional<Rows> result;
        ThreadPool::DispatchProfile stats{};
        if (trial < 0)
            pool.begin_dispatch_profile();
        auto ns = elapsed([&] { result = runner->append_batch(inputs); });
        if (trial < 0)
            stats = pool.end_dispatch_profile();
        if (!result || trace->layers.size() != std::size_t(model.config.layers))
            throw std::runtime_error("missing Prefill");
        check(*result, first);
        std::uint64_t qkv = 0, output = 0, ffn = 0, down = 0;
        for (auto& layer : trace->layers) {
            auto get = [&](Projection p) {
                return layer.projection_ns[static_cast<std::size_t>(p)];
            };
            const bool joint = arm.dispatch != D::Separate;
            if (layer.joint_groups != (joint ? 2u : 0u))
                throw std::runtime_error("unexpected joint groups");
            qkv += joint ? layer.joint_qkv_ns
                         : get(Projection::Query) + get(Projection::Key) + get(Projection::Value);
            ffn += joint ? layer.joint_up_gate_ns : get(Projection::Gate) + get(Projection::Up);
            output += get(Projection::Output);
            down += get(Projection::Down);
        }
        auto head = trace->outer.projection_ns[static_cast<std::size_t>(Projection::Head)];
        auto decoded = runner->append_decode_batch(next);
        if (!decoded)
            throw std::runtime_error("missing Decode");
        check(*decoded, second);
        runner->clear();
        if (runner->stats().kv_live_blocks)
            throw std::runtime_error("leaked KV");
        std::cout << batch << ',' << length << ',' << pool.size() << ',' << trial << ',' << arm.name
                  << ',' << ns << ',' << qkv << ',' << output << ',' << ffn << ',' << down << ','
                  << head << ',' << stats.submissions << ',' << stats.last_worker_ns << ",1\n";
    }
    std::cout.flush();
}

void integrated(const char* path,
                const char* samples,
                int repeats,
                const std::vector<Pool>& pools,
                bool tiles,
                bool verify,
                bool dispatch) {
    std::ifstream file(samples);
    std::vector<TokenId> ids;
    for (std::string line; std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        if (in >> kind >> name && kind == "text")
            for (TokenId id; in >> id;)
                ids.push_back(id);
    }
    if (ids.size() < 128)
        throw std::runtime_error("missing text samples");
    auto model = load_mpfx_decoder(path, 129, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    std::vector<std::shared_ptr<ProjectionScheduler>> schedulers;
    for (auto& p : pools)
        schedulers.push_back(std::make_shared<ProjectionScheduler>(p));
    const auto groups = stages(model.config);
    std::vector<std::pair<int, int>> cases{
        {2, 1}, {4, 4}, {8, 8}, {8, 16}, {16, 16}, {8, 64}, {8, 128}};
    if (dispatch)
        cases.insert(cases.end(), {{4, 64}, {8, 32}});
    for (auto [batch, length] : cases) {
        if (dispatch && batch * length < 16)
            continue;
        std::vector<BatchInput> inputs;
        std::vector<DecodeInput> next;
        Rows first, second;
        for (int j = 0; j < batch; ++j) {
            const auto id = std::to_string(j);
            std::vector<TokenId> prompt;
            for (int k = 0; k < length; ++k)
                prompt.push_back(ids[(j * 97 + k) % ids.size()]);
            inputs.push_back({id, prompt});
            auto context = model.plan.create_context();
            auto row = context.prefill(prompt);
            first.emplace_back(row.data_f32(), row.data_f32() + row.numel());
            const auto& r = first.back();
            next.push_back({id, int(std::max_element(r.begin(), r.end()) - r.begin())});
            auto follow = context.decode(next.back().token);
            second.emplace_back(follow.data_f32(), follow.data_f32() + follow.numel());
        }
        for (int t = dispatch ? -2 : 0; t < repeats; ++t)
            for (std::size_t j = 0; j < pools.size(); ++j) {
                const auto index = (j + pools.size() + t) % pools.size();
                if (dispatch) {
                    if (pools[index]->size() >= 4)
                        dispatch_case(model, schedulers[index], inputs, next, first, second, t);
                    continue;
                }
                if (tiles && (batch * length < 16 || pools[index]->size() < 4))
                    continue;
                for (int arm = 0; arm < (verify ? 2 : tiles ? 5 : 1); ++arm) {
                    // Preserve the original five-way comparison. Verify measures
                    // the final guarded policy against the same baseline.
                    auto variant = variants[verify  ? ((arm + t) % 2) * 4
                                            : tiles ? (arm + t) % 5
                                                    : 0];
                    if (!verify && variant.tile == W8A8Tile::Auto)
                        variant.tile = W8A8Tile::Mixed;
                    auto trace = std::make_shared<DecodeBatchProfile>();
                    auto runner = make_paged_quantized_cpu_runner(model,
                                                                  schedulers[index],
                                                                  {16, batch * 9, 0},
                                                                  default_allocator(),
                                                                  trace,
                                                                  {},
                                                                  true,
                                                                  true,
                                                                  variant.tile,
                                                                  PrefillDispatch::Separate);
                    for (auto& input : inputs)
                        runner->create(input.id);
                    std::optional<Rows> result;
                    auto total = elapsed([&] { result = runner->append_batch(inputs); });
                    if (!result || trace->layers.size() != std::size_t(model.config.layers))
                        throw std::runtime_error("missing packed Prefill");
                    check(*result, first);
                    // Decode replaces the shared profile, so retain Prefill counters first.
                    auto snapshot = std::move(*trace);
                    auto decoded = runner->append_decode_batch(next);
                    if (!decoded)
                        throw std::runtime_error("missing packed Decode");
                    check(*decoded, second);
                    for (const auto& stage : groups) {
                        bool head = stage.projections.front() == Projection::Head;
                        long long ns = 0;
                        auto collect = [&](const DecodeProfile& profile) {
                            for (auto p : stage.projections) {
                                auto value = profile.projection_ns[static_cast<std::size_t>(p)];
                                if (!value)
                                    throw std::runtime_error("missing projection timing");
                                ns += value;
                            }
                        };
                        if (head)
                            collect(snapshot.outer);
                        else
                            for (auto& layer : snapshot.layers)
                                collect(layer);
                        record(tiles ? variant.name : "paged",
                               stage,
                               head ? batch : batch * length,
                               batch,
                               head ? 1 : model.config.layers,
                               *pools[index],
                               t,
                               ns,
                               total,
                               batch * length);
                    }
                    runner->clear();
                    if (runner->stats().kv_live_blocks)
                        throw std::runtime_error("leaked KV");
                    std::cout.flush();
                }
            }
    }
}
} // namespace

int main(int argc, char** argv) try {
    const bool verify =
        argc == 5 && std::string(argv[4]) == "verify" && std::string(argv[2]) != "micro";
    const bool tiles = verify || (argc == 5 && std::string(argv[4]) == "tiles");
    const bool dispatch =
        argc == 5 && std::string(argv[4]) == "dispatch" && std::string(argv[2]) != "micro";
    if (argc != 4 && !tiles && !dispatch)
        throw std::invalid_argument("usage: miniprefix_prefill_gemm model.mpf micro|samples.txt "
                                    "repeats [tiles|verify|dispatch]");
    int repeats = std::stoi(argv[3]);
    if (repeats < 1)
        throw std::invalid_argument("positive repeats required");
    auto kernel = default_w8a8_kernel();
    std::cerr << "W8A8 G64 kernel: "
              << (kernel == W8A8Kernel::AvxVnni ? "AVX-VNNI"
                  : kernel == W8A8Kernel::Avx2  ? "AVX2"
                                                : "scalar")
              << '\n';
    if (tiles && kernel != W8A8Kernel::AvxVnni)
        throw std::runtime_error("tile comparison requires AVX-VNNI");
    std::vector<Pool> pools;
    for (int n : teams)
        pools.push_back(std::make_shared<ThreadPool>(n));
    if (dispatch)
        std::cout << "batch,length,threads,trial,mode,prefill_ns,qkv_ns,o_ns,gate_up_ns,down_ns,"
                     "head_ns,submissions,last_worker_ns,identical\n";
    else
        std::cout << "mode,stage,rows,batch,layers,k,widths,threads,active,trial,ns,prefill_ns,"
                     "tokens,identical\n";
    if (std::string(argv[2]) == "micro") {
#if defined(_M_X64) || defined(__x86_64__)
        micro(argv[1], repeats, pools, tiles);
#else
        throw std::runtime_error("weight flush probe requires x86-64");
#endif
    } else
        integrated(argv[1], argv[2], repeats, pools, tiles, verify, dispatch);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
