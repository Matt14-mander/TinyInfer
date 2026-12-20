#include "../src/backend/cpu/warmup_window.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>

namespace {
constexpr char path[] = "tinyinfer_decoder_fixture.mpf";

template<class T>
void write(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

// Zero residual branches isolate embedding lookup, final RMS and head orientation.
void fixture(bool tied, float scale = 1.f, bool dense = false, bool wide = false, int wide_vocab = 128) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("MPFX0001", 8);
    const int layers = wide ? 2 : 1;
    const int h = wide ? 128 : 2, f = wide ? 192 : 3, vocab = wide ? wide_vocab : 3;
    const int heads = wide ? 2 : 1;
    for (std::int32_t n : {layers, h, f, heads, 1, vocab, 4, 2}) write(out, n);
    write(out, 0.5f);
    write(out, 100.f);
    write<std::uint32_t>(out, tied);
    write<std::uint32_t>(out, 9*layers + (tied ? 2 : 3));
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
    if (wide) {
        tensor("model.embed_tokens.weight", {vocab, h});
        tensor("model.norm.weight", {h});
        if (!tied) tensor("lm_head.weight", {h, vocab});
    } else {
        tensor("model.embed_tokens.weight", {3, 2}, {1, 0, 0, 1, 3, 4});
        tensor("model.norm.weight", {2}, {scale, 2});
        if (!tied) tensor("lm_head.weight", {2, 3}, {5, 6, 7, 8, 9, 10});
    }
    for (int layer = 0; layer < layers; ++layer) {
        const std::string p = "model.layers." + std::to_string(layer) + ".";
        tensor(p + "input_layernorm.weight", {h}, {1, 1});
        tensor(p + "post_attention_layernorm.weight", {h}, {1, 1});
        for (auto proj : {"q", "o"}) tensor(p + "self_attn." + proj + "_proj.weight", {h, h});
        for (auto proj : {"k", "v"}) tensor(p + "self_attn." + proj + "_proj.weight", {h, h/heads});
        tensor(p + "mlp.gate_proj.weight", {h, f});
        tensor(p + "mlp.up_proj.weight", {h, f});
        tensor(p + "mlp.down_proj.weight", {f, h});
    }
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
            rejects<std::invalid_argument>([&] { map_mpfx_decoder(file); });
            auto offline = load_mpfx_decoder(file, 3);
            const auto actual = offline.plan.int8_options();
            if (!actual || actual->group_size != group || actual->fp32_head != mixed ||
                offline.config.tied != tied || offline.config.context != 4 ||
                offline.plan.context_limit() != 3 || offline.plan.dense_kv_bytes() != 3*2*2*sizeof(float) ||
                online.plan.dense_kv_bytes() != offline.plan.dense_kv_bytes() ||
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
void mixed_roundtrip(bool tied) {
    using namespace tinyinfer::cpu;
    const std::string file = std::string(path) + "q";
    rejects<std::invalid_argument>([&] { export_int4_mpfx(path, file); }); // unaligned fixture
    fixture(tied, 1.f, true, true);
    Int4Plan selection;
    selection.overrides.int8_layers.resize(1);
    rejects<std::invalid_argument>([&] { export_int4_mpfx(path, file, selection); });
    selection.overrides.int8_layers.resize(2);
    selection.overrides.int8_head = selection.quantization.fp32_head = true;
    rejects<std::invalid_argument>([&] { export_int4_mpfx(path, file, selection); });
    selection.overrides.max_packed_bytes = 1;
    selection.quantization.fp32_head = false;
    rejects<std::length_error>([&] { export_int4_mpfx(path, file, selection); });
    if (std::filesystem::exists(file)) throw std::runtime_error("failed export left a file");

    for (std::size_t group : {32, 64, 128}) {
        for (int mode : {0, 1, 2}) {
            Int4Plan plan;
            plan.quantization = {group, mode == 2};
            auto& overrides = plan.overrides;
            overrides.int8_head = mode == 1;
            overrides.int8_attention = mode == 2;
            overrides.int8_layers.resize(2);
            if (mode) {
                overrides.int8_layers[0][static_cast<unsigned>(Projection::Query)] = true;
                overrides.int8_layers[0][static_cast<unsigned>(Projection::Gate)] = true;
                overrides.int8_layers[1][static_cast<unsigned>(Projection::Down)] = true;
            }
            auto online = load_mpfx_decoder(path, 3, WeightLayout::Int4K4, plan.quantization, overrides);
            const auto bytes = online.plan.packed_weight_bytes();
            overrides.max_packed_bytes = bytes;
            export_int4_mpfx(path, file, plan);
            rejects<std::runtime_error>([&] { export_int4_mpfx(path, file, plan); });
            rejects<std::invalid_argument>([&] { map_mpfx_decoder(file); });
            auto offline = load_mpfx_decoder(file, 3);
            if (!offline.plan.preinterleaved() || offline.plan.int8_options() ||
                offline.config.tied != tied || offline.plan.packed_weight_bytes() != bytes ||
                std::filesystem::file_size(file) != 56 + 2 + 4*128*(128+5) + bytes + 8)
                throw std::runtime_error("wrong MPFQ0002 size or layout");
            rejects<std::invalid_argument>([&] { load_mpfx_decoder(file, 5); });
            if (mode == 1 && group == 64) {
                std::ifstream input(file, std::ios::binary);
                const std::string original((std::istreambuf_iterator<char>(input)), {});
                input.close();
                if (original.substr(0,8) != "MPFQ0002" || original[56] != 33 || original[57] != 64)
                    throw std::runtime_error("wrong mask order");
                auto malformed = [&](std::string data) {
                    std::ofstream(file, std::ios::binary | std::ios::trunc).write(data.data(), data.size());
                    rejects<std::exception>([&] { load_mpfx_decoder(file); });
                };
                malformed(original.substr(0,57));
                malformed(original + "x");
                auto damaged = original;
                damaged.back() ^= 1;
                malformed(damaged);
                // Recompute FNV so the semantic checks must reject the payload.
                auto corrupt = [&](std::size_t at, unsigned char value) {
                    auto data = original;
                    data[at] = static_cast<char>(value);
                    std::uint64_t hash = 14695981039346656037ULL;
                    for (std::size_t i = 8; i < data.size()-8; ++i) {
                        hash ^= static_cast<unsigned char>(data[i]);
                        hash *= 1099511628211ULL;
                    }
                    std::memcpy(data.data()+data.size()-8, &hash, 8);
                    malformed(data);
                };
                corrupt(48, 6);  // conflicting head flags
                corrupt(56, 128);
                corrupt(52, 7);
                constexpr std::size_t head = 58 + 4*128*129;
                corrupt(head, 128); // forbidden -128
                corrupt(head + 128*128 + 3, 255); // negative or nonfinite scale
                constexpr auto key = head + 2*(128*128 + 2*128*4) + 2*128*4;
                corrupt(key, 0x80);
                corrupt(key, 0x08);
            }
            std::filesystem::remove(file);
            auto a = online.plan.create_context();
            auto b = offline.plan.create_context();
            auto equal = [](const tinyinfer::Tensor& x, const tinyinfer::Tensor& y) {
                if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
                    throw std::runtime_error("mixed logits mismatch");
            };
            equal(a.prefill({0, 75}), b.prefill({0, 75}));
            equal(a.decode(127), b.decode(127));
            rejects<std::length_error>([&] { b.decode(0); });
            a.reset();
            b.reset();
            equal(a.prefill({27}), b.prefill({27}));
        }
    }
}

void mapped_roundtrip(bool tied) {
    using namespace tinyinfer::cpu;
    fixture(tied, 1.f, true, true);
    const std::string file = std::string(path) + ".aligned";
    rejects<std::invalid_argument>([&] { map_mpfx_decoder(path); });
    for (std::size_t group : {32, 64, 128}) {
        Int4Plan plan;
        plan.quantization = {group, group == 128};
        plan.overrides.int8_head = group == 64;
        plan.overrides.int8_layers.resize(2);
        plan.overrides.int8_layers[0][5] = true;
        plan.overrides.int8_layers[1][6] = true;
        export_mapped_mpfx(path, file, plan);
        rejects<std::invalid_argument>([&] { map_mpfx_decoder(file, 5); });
        {
            auto copied = load_mpfx_decoder(file, 3);
            auto mapped = map_mpfx_decoder(file, 3);
            if (!mapped.plan.memory_mapped() || copied.plan.memory_mapped() ||
                mapped.plan.packed_weight_bytes() != copied.plan.packed_weight_bytes())
                throw std::runtime_error("incorrect mapped storage");
            auto a = copied.plan.create_context();
            // The temporary model is destroyed before the first use of this context.
            auto b = map_mpfx_decoder(file, 3).plan.create_context();
            auto c = mapped.plan.create_context();
            auto equal = [](const tinyinfer::Tensor& x, const tinyinfer::Tensor& y) {
                if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
                    throw std::runtime_error("mapped logits mismatch");
            };
            equal(a.prefill({1, 67}), b.prefill({1, 67}));
            equal(a.decode(72), b.decode(72));
            rejects<std::length_error>([&] { b.decode(0); });
            b.reset();
            equal(b.prefill({1}), c.prefill({1}));
            equal(b.decode(33), c.decode(33));
        }
        std::ifstream input(file, std::ios::binary);
        const std::string original((std::istreambuf_iterator<char>(input)), {});
        input.close();
        if (original.substr(0,8) != "MPFQ0003") throw std::runtime_error("missing aligned tag");
        auto malformed = [&](std::string data) {
            std::ofstream(file, std::ios::binary | std::ios::trunc).write(data.data(), data.size());
            rejects<std::exception>([&] { map_mpfx_decoder(file); });
            rejects<std::exception>([&] { load_mpfx_decoder(file); });
        };
        malformed("");
        malformed(original.substr(0, 9));
        malformed(original.substr(0, original.size()-1));
        malformed(original + "x");
        for (auto offset : std::vector<std::size_t>{56, 58, 64, original.size()-1}) {
            auto data = original;
            data[offset] ^= 1;
            malformed(data);
        }
        std::filesystem::remove(file);
    }
}

void warmup_window() {
    using namespace tinyinfer::cpu;
    for (bool adaptive : {false, true}) {
        detail::WarmupWindow window(adaptive);
        WarmupStats stats;
        stats.window = stats.peak_window = 2;
        for (int i = 0; i < 8; ++i) window.observe(true, stats);
        if (stats.window != (adaptive ? 6u : 2u)) throw std::runtime_error("window upper bound");
        for (int i = 0; i < 5; ++i) window.observe(i == 2, stats);
        if (stats.window != (adaptive ? 6u : 2u)) throw std::runtime_error("window hysteresis");
        window.observe(false, stats);
        if (stats.window != (adaptive ? 5u : 2u)) throw std::runtime_error("window shrink");
        for (int i = 0; i < 20; ++i) window.observe(false, stats);
        if (stats.window != (adaptive ? 1u : 2u) || stats.peak_window != (adaptive ? 6u : 2u))
            throw std::runtime_error("window lower bound or high water mark");
    }
}

void cost_window() {
    using namespace tinyinfer::cpu;
    detail::CostWindow window;
    WarmupStats stats;
    stats.window = stats.peak_window = 2;
    window.observe(100, 200, stats);
    if (stats.window != 3) throw std::runtime_error("missing cost margin");
    window.observe(100, 20, stats);
    if (stats.window != 2) throw std::runtime_error("incorrect EWMA");
    window.observe(1, 5000, stats);
    if (stats.window != 6) throw std::runtime_error("unbounded lookahead");
    window.observe(5000, 1, stats);
    if (stats.window != 5) throw std::runtime_error("abrupt contraction");
    for (int i = 0; i < 8; ++i) window.observe(5000, 1, stats);
    if (stats.window != 2 || stats.peak_window != 6 || stats.samples != 12 ||
        stats.compute_ns != 45201 || stats.check_ns != 5229)
        throw std::runtime_error("invalid cost stats");
    detail::CostWindow zero;
    WarmupStats empty;
    zero.observe(0, 0, empty);
    if (empty.window != 2) throw std::runtime_error("zero duration sample");
}

void segmented_roundtrip(bool tied) {
    using namespace tinyinfer::cpu;
    fixture(tied, 1.f, true, true);
    const std::string file = std::string(path) + ".segments";
    for (std::size_t group : {32, 128, 64}) {
        Int4Plan plan;
        plan.quantization = {group, group == 128};
        plan.overrides.int8_head = group == 64;
        plan.overrides.int8_layers.resize(2);
        plan.overrides.int8_layers[0][1] = true;
        plan.overrides.int8_layers[1][5] = true;
        export_segmented_mpfx(path, file, plan);
        auto ref = load_mpfx_decoder(path, 4, WeightLayout::Int4K4,
                                     plan.quantization, plan.overrides);
        auto baseline = ref.plan.create_context();
        const auto first = baseline.prefill({0, 32, 67});
        const auto next = baseline.decode(127);
        if (group == 64) {
            auto pool = std::make_shared<ThreadPool>(3);
            auto scheduler = std::make_shared<ProjectionScheduler>(pool, ProjectionScheduler::Policy::Stable);
            auto ctx = ref.plan.create_context();
            rejects<std::invalid_argument>([&] { ctx.set_projection_scheduler(scheduler); });
            ctx.set_thread_pool(pool);
            ctx.enable_joint_decode();
            ctx.set_decode_teams({2});
            ctx.set_projection_scheduler(scheduler);
            if (ctx.decode_teams()[0] != 2) throw std::runtime_error("manual override lost");
            ctx.set_decode_teams({});
            const auto cached = ctx.decode_teams();
            if (cached == DecodeTeams{}) throw std::runtime_error("absent automatic teams");
            pool->begin_dispatch_profile();
            for (int repeat = 0; repeat < 2; ++repeat) {
                ctx.reset();
                ctx.set_projection_scheduler(scheduler);
                ctx.set_thread_pool(pool);
                ctx.enable_joint_decode(repeat == 0);
                const auto pre = ctx.prefill({0, 32, 67});
                const auto dec = ctx.decode(127);
                if (std::memcmp(pre.data(), first.data(), pre.size_bytes()) ||
                    std::memcmp(dec.data(), next.data(), dec.size_bytes()))
                    throw std::runtime_error("automatic logits mismatch");
            }
            ctx.enable_joint_decode();
            if (ctx.decode_teams() != cached) throw std::runtime_error("cache lost after reset");
            // This fixture's matrices are below both the Prefill dispatch
            // threshold and the smallest automatic team. Any submission
            // would mean calibration ran again or a stale override survived.
            if (pool->end_dispatch_profile().submissions)
                throw std::runtime_error("cached tiny projection dispatched");
            auto continued = ref.plan.create_context(tinyinfer::default_allocator(), 1);
            continued.set_thread_pool(pool);
            continued.enable_joint_decode();
            continued.set_decode_teams({2});
            DecodeProfile profile;
            continued.append({0});
            const auto tail = continued.append({32,67}, &profile);
            if (profile.chunks != 2 || profile.joint_groups ||
                std::memcmp(tail.data(),first.data(),first.size_bytes()))
                throw std::runtime_error("incremental prefill entered joint decode");
            const auto automatic = continued.append({127}, &profile);
            if (profile.joint_groups != 4 || std::memcmp(automatic.data(),next.data(),next.size_bytes()))
                throw std::runtime_error("automatic decode did not reuse incremental KV");
            continued.reset();
            continued.prefill({0,32,67});
            const auto explicit_tail = continued.append({127}, AppendMode::Prefill, &profile);
            if (profile.joint_groups || std::memcmp(explicit_tail.data(),next.data(),next.size_bytes()))
                throw std::runtime_error("explicit single-row prefill used decode teams");
            ctx.reset();
            ctx.set_decode_teams({2});
            pool->begin_dispatch_profile();
            ctx.prefill({0, 32, 67});
            if (pool->end_dispatch_profile().submissions)
                throw std::runtime_error("decode override changed prefill");
            pool->begin_dispatch_profile();
            ctx.decode(127);
            if (pool->end_dispatch_profile().submissions != 2)
                throw std::runtime_error("manual joint dispatch ignored");
            ctx.set_decode_teams({});
            ctx.set_projection_scheduler(nullptr);
            if (ctx.decode_teams() != DecodeTeams{}) throw std::runtime_error("legacy not restored");
            ctx.set_projection_scheduler(scheduler);
            ctx.set_decode_teams({0,0,0,2});
            ctx.set_thread_pool(std::make_shared<ThreadPool>(3));
            if (ctx.decode_teams() != DecodeTeams{0,0,0,2})
                throw std::runtime_error("stale decisions or manual override lost");
        }
        for (auto policy : {WeightLoading::Eager, WeightLoading::OnDemand, WeightLoading::Prefetch,
                            WeightLoading::AsyncFixed, WeightLoading::AsyncAdaptive, WeightLoading::AsyncCost}) {
            auto model = map_segmented_mpfx(file, 4, policy);
            if (model.plan.context_limit() != 4 || model.plan.dense_kv_bytes() != 2*4*64*2*sizeof(float))
                throw std::runtime_error("mapped GQA KV budget mismatch");
            const auto bytes = model.plan.projection_bytes();
            std::size_t total = 0;
            for (auto n : bytes) total += n;
            const auto head_codes = group == 64 ? 128*128 : 128*128/2;
            const std::size_t head_bytes = group == 128 ? 128*128*4 : head_codes + 128*128/group*4;
            if (bytes != ref.plan.projection_bytes() || total != model.plan.packed_weight_bytes() ||
                bytes.back() != head_bytes)
                throw std::runtime_error("projection byte breakdown mismatch");
            auto run = [&] {
                auto ctx = model.plan.create_context();
                auto equal = [](const tinyinfer::Tensor& x, const tinyinfer::Tensor& y) {
                    if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
                        throw std::runtime_error("segmented logits mismatch");
                };
                equal(first, ctx.prefill({0, 32, 67}));
                equal(next, ctx.decode(127));
                ctx.reset();
                equal(first, ctx.prefill({0, 32, 67}));
            };
            auto concurrent = std::async(std::launch::async, run);
            run();
            concurrent.get();
            const auto stats = model.plan.warmup_stats();
            if (policy == WeightLoading::AsyncFixed || policy == WeightLoading::AsyncAdaptive ||
                policy == WeightLoading::AsyncCost) {
                if (stats.validated != 3 || stats.waits > 3 || stats.peak_window < 2 ||
                    stats.window < 1 || stats.window > stats.peak_window || stats.peak_window > 6 ||
                    (policy == WeightLoading::AsyncFixed && (stats.window != 2 || stats.peak_window != 2)))
                    throw std::runtime_error("invalid shared warmup counters");
                if (policy == WeightLoading::AsyncCost) {
                    if (stats.samples != 2 || !stats.compute_ns || !stats.check_ns ||
                        stats.window_sum < 4 || stats.window_sum > 12 || stats.window < 2)
                        throw std::runtime_error("cost samples duplicated or missing");
                } else if (stats.samples || stats.compute_ns || stats.check_ns || stats.window_sum) {
                    throw std::runtime_error("unexpected cost sampling");
                }
                // Abandon before first use, including workers blocked on the window.
                for (int i = 0; i < 3; ++i) map_segmented_mpfx(file, 4, policy);
            } else if (stats.validated || stats.waits || stats.window || stats.peak_window || stats.wait_ns) {
                throw std::runtime_error("unexpected background work");
            }
        }
        rejects<std::invalid_argument>([&] { map_mpfx_decoder(file); });
        rejects<std::invalid_argument>([&] { map_segmented_mpfx(file, 5); });
        if (group != 64) std::filesystem::remove(file);
    }
    std::ifstream input(file, std::ios::binary);
    const std::string original((std::istreambuf_iterator<char>(input)), {});
    input.close();
    auto replace = [&](std::string data) {
        std::ofstream(file, std::ios::binary | std::ios::trunc).write(data.data(), data.size());
    };
    constexpr std::size_t embedding = 64;
    constexpr std::size_t chunk = 32*128*4;
    constexpr std::size_t head = embedding + 4*chunk + 128*4;
    constexpr std::size_t layer = head + 128*128 + 128*2*4;
    for (auto offset : {embedding + 3*chunk, head, layer}) {
        auto data = original;
        data.at(offset) ^= 1;
        replace(data);
        rejects<std::runtime_error>([&] { map_segmented_mpfx(file, 4); });
        for (auto policy : {WeightLoading::OnDemand, WeightLoading::Prefetch,
                            WeightLoading::AsyncFixed, WeightLoading::AsyncAdaptive, WeightLoading::AsyncCost}) {
            // The context alone retains both the mapping and the validation state.
            auto ctx = map_segmented_mpfx(file, 4, policy).plan.create_context(tinyinfer::default_allocator(), 1);
            if (offset < head) {
                ctx.prefill({1, 2});
                rejects<std::runtime_error>([&] { ctx.decode(127); });
                if (ctx.length() != 2) throw std::runtime_error("failed decode committed");
                const auto staged = ctx.projected_rows();
                DecodeProfile profile;
                profile.chunks = 99;
                rejects<std::runtime_error>([&] { ctx.append({32,127}, &profile); });
                if (ctx.length() != 2 || ctx.projected_rows() != staged+2 || profile.chunks != 99)
                    throw std::runtime_error("corrupt second chunk published earlier work");
                auto clean = map_segmented_mpfx(file, 4, WeightLoading::OnDemand).plan.create_context();
                const auto expected = clean.prefill({1,2,31,40});
                const auto retry = ctx.append({31,40});
                if (std::memcmp(expected.data(), retry.data(), expected.size_bytes()))
                    throw std::runtime_error("retry observed uncommitted KV");
            } else {
                for (int attempt = 0; attempt < 2; ++attempt)
                    rejects<std::runtime_error>([&] { ctx.prefill({1}); });
                if (ctx.length()) throw std::runtime_error("failed prefill committed");
            }
        }
    }
    for (auto offset : {std::size_t(56), original.size()-9, original.size()-1}) {
        auto data = original;
        data[offset] ^= 1;
        replace(data);
        for (auto policy : {WeightLoading::OnDemand, WeightLoading::AsyncFixed, WeightLoading::AsyncAdaptive, WeightLoading::AsyncCost})
            rejects<std::exception>([&] { map_segmented_mpfx(file, 4, policy); });
    }
    replace(original.substr(0, original.size()-1));
    rejects<std::runtime_error>([&] { map_segmented_mpfx(file, 4, WeightLoading::Prefetch); });
    std::filesystem::remove(file);
}

// Last embedding segment has only one row. The INT8 head has a panel tail
// and its scale block needs alignment padding.
void segmented_tail() {
    using namespace tinyinfer::cpu;
    fixture(false, 1.f, true, true, 129);
    const std::string file = std::string(path) + ".tail";
    Int4Plan plan;
    plan.quantization.group_size = 64;
    plan.overrides.int8_head = true;
    export_segmented_mpfx(path, file, plan);
    {
        auto a = load_mpfx_decoder(path, 4, WeightLayout::Int4K4,
                                    plan.quantization, plan.overrides).plan.create_context();
        auto b = map_segmented_mpfx(file, 4, WeightLoading::OnDemand).plan.create_context();
        auto x = a.prefill({128, 127});
        auto y = b.prefill({128, 127});
        if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
            throw std::runtime_error("segment tail mismatch");
    }
    std::filesystem::remove(file);
}

void immutable_buffer() {
    using namespace tinyinfer;
    auto owner = std::make_shared<std::array<float, 2>>(std::array<float, 2>{4, 7});
    std::weak_ptr<const void> weak = owner;
    {
        auto buffer = std::make_shared<Buffer>(std::shared_ptr<const void>(owner, owner->data()),
                                               2*sizeof(float), alignof(float));
        owner.reset();
        auto t = Tensor::from_storage({2}, DataType::Float32, Storage(buffer, 0, 2*sizeof(float)));
        auto slice = t.narrow(0, 1, 1);
        rejects<std::logic_error>([&] { t.data<float>(); });
        rejects<std::logic_error>([&] { slice.at(0) = 2; });
        rejects<std::logic_error>([&] { buffer->data(); });
        if (std::as_const(slice).at(0) != 7) throw std::runtime_error("bad immutable slice");
        auto copy = slice;
        copy.at(0) = 2;
        if (std::as_const(slice).at(0) != 7) throw std::runtime_error("aliased deep copy");
    }
    if (!weak.expired()) throw std::runtime_error("immutable buffer leaked");
}

void selection_file() {
    using namespace tinyinfer::cpu;
    const std::string name = std::string(path) + ".plan";
    for (const auto* data : {"64 2 -1 0", "16 2 100 0", "64 2 100 1 0 1 0 1",
                             "64 2 100 0 2 0", "64 2 100 0 0 7", "64 2 100 0 0"}) {
        std::ofstream(name) << data;
        rejects<std::invalid_argument>([&] { read_int4_plan(name); });
    }
    std::ofstream(name) << "64 2 12345 1\n0 5\n1 6\n";
    auto plan = read_int4_plan(name);
    std::filesystem::remove(name);
    if (!plan.overrides.int8_layers[0][5] || !plan.overrides.int8_layers[1][6] ||
        !plan.overrides.int8_head || plan.overrides.max_packed_bytes != 12345)
        throw std::runtime_error("incorrect mixed plan");
}
}  // namespace

int main() try {
    using tinyinfer::cpu::load_mpfx_decoder;
    segmented_tail();
    immutable_buffer();
    warmup_window();
    cost_window();
    selection_file();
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
        mixed_roundtrip(tied);
        mapped_roundtrip(tied);
        segmented_roundtrip(tied);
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
