#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <psapi.h>
#endif

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int32_t>;
constexpr int prompt = 32, steps = 64;
constexpr WeightLayout layouts[] = {WeightLayout::Int8Panel64, WeightLayout::Int4K4};
constexpr const char* names[] = {"w8a8", "w4a8"};

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

MpfxDecoder load(const char* path, int id) {
    auto model = load_mpfx_decoder(path, prompt + steps, layouts[id], {128, false});
    if (!id)
        model.plan.preinterleave_w8a8();
    return model;
}

std::vector<std::pair<std::string, Tokens>> samples(const char* path, bool chat = false) {
    std::ifstream file(path);
    std::vector<std::pair<std::string, Tokens>> texts;
    for (std::string line; std::getline(file, line);) {
        std::istringstream row(line);
        std::string type, name;
        row >> type >> name;
        if (type != (chat ? "chat" : "text"))
            continue;
        Tokens ids;
        for (int token; row >> token;)
            ids.push_back(token);
        if (!row.eof() || ids.empty() || (!chat && ids.size() < prompt + steps))
            throw std::runtime_error("short text");
        texts.emplace_back(name, std::move(ids));
    }
    if (texts.empty())
        throw std::runtime_error("missing text samples");
    return texts;
}

std::shared_ptr<ThreadPool> make_pool() {
    return std::make_shared<ThreadPool>(
        16, ThreadPolicy::Hybrid, CoreAffinity::Unbound, 40, SpinPolicy::Adaptive);
}

struct Run {
    std::array<Tensor, steps + 1> logits;
    double decode_ms;
};

Run run(DecodeContext& ctx, const Tokens& ids, const std::shared_ptr<ThreadPool>& pool) {
    ctx.reset();
    ctx.set_thread_pool(pool);
    ctx.set_decode_teams({6, 1, 1, 6, 9, 9, 9, 16});
    ctx.enable_joint_decode(true);
    Run result;
    result.logits[0] = ctx.prefill(Tokens(ids.begin(), ids.begin() + prompt));
    auto start = Clock::now();
    for (int i = 0; i < steps; ++i)
        result.logits[i + 1] = ctx.decode(ids[prompt + i]);
    result.decode_ms = ms(start) / steps;
    return result;
}

void errors(std::ostream& out,
            const std::string& name,
            const Run& ref,
            const Run& test,
            const char* mode = nullptr) {
    for (int i = 0; i <= steps; ++i) {
        const auto n = ref.logits[i].numel();
        if (n != test.logits[i].numel())
            throw std::runtime_error("vocab size mismatch");
        const auto* a = ref.logits[i].data<float>();
        const auto* b = test.logits[i].data<float>();
        double abs = 0, sq = 0, peak = 0, aa = 0, bb = 0, ab = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const double x = a[j], y = b[j], d = std::abs(x - y);
            if (!std::isfinite(d))
                throw std::runtime_error("nonfinite logits");
            abs += d;
            sq += d * d;
            peak = std::max(peak, d);
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        if (!aa || !bb)
            throw std::runtime_error("zero norm logits");
        if (mode)
            out << mode << ',';
        out << name << ',' << i << ',' << n << ',' << abs / n << ',' << std::sqrt(sq / n) << ','
            << peak << ',' << ab / std::sqrt(aa * bb) << ',' << (std::max_element(a, a + n) - a)
            << ',' << (std::max_element(b, b + n) - b) << '\n';
    }
}

void compare(const char* path, const char* input, const char* report) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(report);
    out << std::setprecision(10) << "text,step,vocab,mae,rmse,max_abs,cosine,w8_top1,w4_top1\n";
    auto w8 = load(path, 0), w4 = load(path, 1);
    DecodeContext contexts[] = {w8.plan.create_context(), w4.plan.create_context()};
    auto pool = make_pool();
    std::cout << "text,threads,trial,slot,mode,decode_ms\n";
    int text = 0;
    for (const auto& [name, ids] : samples(input)) {
        const Run ref[] = {run(contexts[0], ids, nullptr), run(contexts[1], ids, nullptr)};
        errors(out, name, ref[0], ref[1]);
        for (int trial = -1; trial < 4; ++trial) {
            for (int slot = 0; slot < 2; ++slot) {
                const int id = (trial + slot + text + 1) % 2;
                const auto result = run(contexts[id], ids, pool);
                for (int i = 0; i <= steps; ++i) {
                    const auto& a = ref[id].logits[i];
                    const auto& b = result.logits[i];
                    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
                        throw std::runtime_error("parallel mismatch at step " + std::to_string(i));
                }
                if (trial >= 0)
                    std::cout << name << ",16," << trial << ',' << slot << ',' << names[id] << ','
                              << result.decode_ms << std::endl;
            }
        }
        ++text;
    }
    out.close();
}

void report_memory(const MpfxDecoder& model, const DecodeContext& ctx, const std::string& name) {
    const auto& c = model.config;
    const auto packed = model.plan.packed_weight_bytes();
    const auto total =
        packed + sizeof(float) * c.hidden * (std::size_t(c.vocabulary) + 2 * c.layers + 1);
    std::cout << name << ',' << packed << ',' << total << ',' << ctx.w8a8_workspace_bytes() << ','
              << (ctx.w8a8_kernel() == W8A8Kernel::AvxVnni);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX info{};
    if (!GetProcessMemoryInfo(
            GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&info), sizeof(info)))
        throw std::runtime_error("process memory query failed");
    std::cout << ',' << info.WorkingSetSize << ',' << info.PrivateUsage << ','
              << info.PeakWorkingSetSize;
#else
    std::cout << ",,,";
#endif
    std::cout << '\n';
}

void memory(const char* path, const char* input, int id) {
    auto model = load(path, id);
    auto ctx = model.plan.create_context();
    run(ctx, samples(input).front().second, make_pool());
    report_memory(model, ctx, names[id]);
}

std::ofstream csv(const std::filesystem::path& path, const char* header) {
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path);
    file << std::setprecision(12) << header << '\n';
    return file;
}

int best(const Tensor& y) {
    const auto* p = y.data<float>();
    for (std::size_t i = 0; i < y.numel(); ++i)
        if (!std::isfinite(p[i]))
            throw std::runtime_error("nonfinite logit");
    return static_cast<int>(std::max_element(p, p + y.numel()) - p);
}

// Score the complete frozen documents, resetting before each, then generate
// independently without forcing tokens from the reference model.
void quality(DecodeContext& ctx, const char* input, int eos, const std::filesystem::path& dir) {
    auto loss = csv(dir / "loss.csv", "text,position,target,top1,nll");
    for (const auto& [name, ids] : samples(input)) {
        ctx.reset();
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const auto y = i == 1 ? ctx.prefill({ids[0]}) : ctx.decode(ids[i - 1]);
            const auto* p = y.data<float>();
            const int top = best(y);
            if (ids[i] < 0 || std::size_t(ids[i]) >= y.numel())
                throw std::invalid_argument("bad target");
            double sum = 0;
            for (std::size_t j = 0; j < y.numel(); ++j)
                sum += std::exp(double(p[j]) - p[top]);
            loss << name << ',' << i << ',' << ids[i] << ',' << top << ','
                 << std::log(sum) + double(p[top]) - p[ids[i]] << '\n';
        }
    }
    auto chat = csv(dir / "chat.csv", "prompt,step,token");
    for (const auto& [name, ids] : samples(input, true)) {
        ctx.reset();
        auto y = ctx.prefill(ids);
        for (int i = 0; i < 32; ++i) {
            const int token = best(y);
            chat << name << ',' << i << ',' << token << '\n';
            if (token == eos || i == 31)
                break;
            y = ctx.decode(token);
        }
    }
}

MpfxDecoder
load_variant(const char* path, const std::string& name, const char* plan_path = nullptr) {
    const bool baseline = name == "w8a8";
    std::size_t group = 128;
    Int4Overrides overrides;
    if (plan_path) {
        if (baseline)
            throw std::invalid_argument("cannot override baseline");
        auto plan = read_int4_plan(plan_path);
        group = plan.quantization.group_size;
        overrides = std::move(plan.overrides);
    } else if (!baseline) {
        const auto sep = name.find('_');
        const auto size = name.substr(0, sep);
        if (size != "g32" && size != "g64" && size != "g128")
            throw std::invalid_argument("bad group");
        group = std::stoul(size.substr(1));
        const auto suffix = sep == std::string::npos ? "" : name.substr(sep);
        if (suffix != "" && suffix != "_head" && suffix != "_attn" && suffix != "_both")
            throw std::invalid_argument("bad override");
        overrides = {suffix == "_head" || suffix == "_both",
                     suffix == "_attn" || suffix == "_both"};
    }
    const auto layout = baseline ? WeightLayout::Int8Panel64 : WeightLayout::Int4K4;
    auto candidate = load_mpfx_decoder(path, 256, layout, {group, false}, overrides);
    if (baseline)
        candidate.plan.preinterleave_w8a8();
    return candidate;
}

// P10.7.4 uses the same G64 granularity and source checkpoint throughout.
constexpr const char* modes[] = {"fp32", "w8a32", "w8a8", "w4a8", "mixed"};

MpfxDecoder acceptance_model(const char* path, const std::string& mode, const char* plan) {
    if (mode == "fp32")
        return load_mpfx_decoder(path, 256, WeightLayout::Panel64);
    if (mode == "w4a8")
        return load_variant(path, "g64");
    if (mode == "mixed") {
        const auto mixed = read_int4_plan(plan);
        if (mixed.quantization.group_size != 64)
            throw std::invalid_argument("expected G64 mixed plan");
        return load_mpfx_decoder(
            path, 256, WeightLayout::Int4K4, mixed.quantization, mixed.overrides);
    }
    if (mode != "w8a32" && mode != "w8a8")
        throw std::invalid_argument("bad precision");
    auto model = load_mpfx_decoder(path, 256, WeightLayout::Int8Panel64, {64, false});
    if (mode == "w8a8")
        model.plan.preinterleave_w8a8();
    return model;
}

void configure(DecodeContext& ctx,
               const std::shared_ptr<ThreadPool>& pool,
               const std::string& mode) {
    if (ctx.w8a8_kernel().has_value() != (mode != "fp32" && mode != "w8a32"))
        throw std::runtime_error("unexpected activation precision");
    ctx.set_thread_pool(pool);
    ctx.enable_joint_decode();
}

void score_mode(const char* path,
                const char* input,
                const char* plan,
                const std::string& mode,
                const std::filesystem::path& dir) {
    const auto start = Clock::now();
    auto model = acceptance_model(path, mode, plan);
    const auto load_ms = ms(start);
    auto ctx = model.plan.create_context();
    configure(ctx, std::make_shared<ThreadPool>(4), mode);
    const auto ids = samples(input).front().second;
    const auto first = Clock::now();
    best(ctx.prefill(Tokens(ids.begin(), ids.begin() + prompt)));
    const auto first_ms = ms(first);
    std::cout << load_ms << ',' << first_ms << ',';
    report_memory(model, ctx, mode);
    quality(ctx, input, model.config.eos, dir);
}

// Rotate across documents, keeping one context per mode. Compare the same
// teacher-forced positions only after all timed forwards for that document.
void acceptance_timing(const char* path,
                       const char* input,
                       const char* plan,
                       const std::filesystem::path& dir) {
    auto pool = std::make_shared<ThreadPool>(4);
    std::vector<std::unique_ptr<DecodeContext>> contexts;
    for (auto mode : modes) {
        auto model = acceptance_model(path, mode, plan);
        std::unique_ptr<DecodeContext> ctx(new DecodeContext(model.plan.create_context()));
        configure(*ctx, pool, mode);
        contexts.push_back(std::move(ctx));
    }
    const auto texts = samples(input);
    auto times = csv(dir / "time.csv", "text,slot,mode,step,ms");
    auto diff =
        csv(dir / "errors.csv", "mode,text,step,vocab,mae,rmse,max_abs,cosine,fp_top1,top1");
    for (std::size_t doc = 0; doc < texts.size(); ++doc) {
        const auto& [name, ids] = texts[doc];
        const Tokens prefix(ids.begin(), ids.begin() + prompt);
        std::array<Run, std::size(modes)> results;
        for (std::size_t slot = 0; slot < contexts.size(); ++slot) {
            const auto id = (doc + slot) % contexts.size();
            auto& ctx = *contexts[id];
            ctx.reset();
            if (!doc) {
                ctx.prefill(prefix);
                ctx.decode(ids[prompt]);
                ctx.reset();
            }
            std::array<double, steps + 1> elapsed{};
            auto& logits = results[id].logits;
            for (int i = 0; i <= steps; ++i) {
                const auto start = Clock::now();
                logits[i] = i ? ctx.decode(ids[prompt + i - 1]) : ctx.prefill(prefix);
                elapsed[i] = ms(start);
            }
            for (int i = 0; i <= steps; ++i)
                times << name << ',' << slot << ',' << modes[id] << ',' << i << ',' << elapsed[i]
                      << '\n';
        }
        for (std::size_t id = 0; id < contexts.size(); ++id)
            errors(diff, name, results.front(), results[id], modes[id]);
    }
}

// Offset four-token windows so every position is observed as an append
// endpoint. A three-row workspace forces a one-row tail in each full window.
void verify_append(const char* path, const char* input, const char* plan, const char* dump) {
    std::ofstream raw;
    if (dump) {
        raw.exceptions(std::ios::failbit | std::ios::badbit);
        raw.open(dump, std::ios::binary);
    }
    auto pool = std::make_shared<ThreadPool>(4);
    const auto texts = samples(input);
    constexpr int length = prompt + steps;
    std::cout << "mode,text,position,start,chunks,vocab,identical\n";
    for (auto mode : modes) {
        auto model = acceptance_model(path, mode, plan);
        auto ref = model.plan.create_context();
        auto ctx = model.plan.create_context(default_allocator(), 3);
        configure(ref, pool, mode);
        configure(ctx, pool, mode);
        for (const auto& [name, ids] : texts) {
            ref.reset();
            std::vector<Tensor> expected;
            expected.push_back(ref.prefill({ids.front()}));
            for (int i = 1; i < length; ++i)
                expected.push_back(ref.decode(ids[i]));
            for (int offset = 1; offset <= 4; ++offset) {
                ctx.reset();
                int start = 0;
                for (int end = offset; end <= length; end += 4) {
                    DecodeProfile profile;
                    auto actual =
                        ctx.append(Tokens(ids.begin() + start, ids.begin() + end), &profile);
                    const auto& target = expected[end - 1];
                    if (ctx.length() != static_cast<std::size_t>(end) ||
                        profile.chunks != static_cast<std::size_t>((end - start + 2) / 3) ||
                        profile.joint_groups || actual.shape() != target.shape() ||
                        std::memcmp(actual.data(), target.data(), target.size_bytes()))
                        throw std::runtime_error(std::string(mode) + " append mismatch: " + name +
                                                 " at " + std::to_string(end));
                    std::cout << mode << ',' << name << ',' << end << ',' << start << ','
                              << profile.chunks << ',' << target.numel() << ",1\n";
                    if (dump)
                        raw.write(static_cast<const char*>(actual.data()), actual.size_bytes());
                    start = end;
                }
                // A subsequent automatic one-token append must see the same KV.
                if (start < length) {
                    auto next = ctx.append({ids[start]});
                    if (next.shape() != expected[start].shape() ||
                        std::memcmp(next.data(), expected[start].data(), next.size_bytes()))
                        throw std::runtime_error("decode after incremental prefill mismatch");
                }
            }
        }
    }
    if (dump)
        raw.close();
}

void sweep(const char* path,
           const char* input,
           const std::string& name,
           const std::filesystem::path& dir,
           const char* plan_path = nullptr) {
    auto candidate = load_variant(path, name, plan_path);
    auto ctx = candidate.plan.create_context();
    auto pool = make_pool();
    const auto texts = samples(input);
    run(ctx, texts.front().second, pool);
    report_memory(candidate, ctx, name);
    quality(ctx, input, candidate.config.eos, dir);
    if (name == "w8a8")
        return;

    auto reference = load_mpfx_decoder(path, 256, layouts[0], {128, false});
    reference.plan.preinterleave_w8a8();
    auto base = reference.plan.create_context();
    auto logits =
        csv(dir / "logits.csv", "text,step,vocab,mae,rmse,max_abs,cosine,w8_top1,w4_top1");
    auto times = csv(dir / "decode.csv", "text,trial,slot,mode,decode_ms");
    int text = 0;
    for (const auto& [key, ids] : texts) {
        const Run warm[] = {run(base, ids, pool), run(ctx, ids, pool)};
        errors(logits, key, warm[0], warm[1]);
        for (int trial = 0; trial < 2; ++trial) {
            for (int slot = 0; slot < 2; ++slot) {
                const int id = (slot + trial + text) % 2;
                auto result = run(id ? ctx : base, ids, pool);
                for (int i = 0; i <= steps; ++i) {
                    const auto& a = warm[id].logits[i];
                    const auto& b = result.logits[i];
                    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
                        throw std::runtime_error("unstable logits");
                }
                times << key << ',' << trial << ',' << slot << ',' << (id ? name : "w8a8") << ','
                      << result.decode_ms << '\n';
            }
        }
        ++text;
    }
}

// Interleave the finalists in one process so changing clock rates affect
// all schemes. Use only the independent sweep runs for memory accounting.
void finalists(const char* path,
               const char* input,
               const std::vector<std::pair<std::string, const char*>>& variants) {
    std::vector<std::unique_ptr<DecodeContext>> contexts;
    for (const auto& [name, plan] : variants)
        contexts.push_back(std::unique_ptr<DecodeContext>(
            new DecodeContext(load_variant(path, name, plan).plan.create_context())));
    const int count = static_cast<int>(contexts.size());
    auto pool = make_pool();
    std::cout << "text,trial,slot,mode,decode_ms\n";
    for (const auto& [key, ids] : samples(input)) {
        std::vector<Run> warm(count);
        for (int i = 0; i < count; ++i)
            warm[i] = run(*contexts[i], ids, pool);
        for (int trial = 0; trial < count; ++trial) {
            for (int slot = 0; slot < count; ++slot) {
                const int id = (slot + trial) % count;
                const auto result = run(*contexts[id], ids, pool);
                for (int i = 0; i <= steps; ++i) {
                    const auto& a = warm[id].logits[i];
                    const auto& b = result.logits[i];
                    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
                        throw std::runtime_error("unstable finalist logits");
                }
                std::cout << key << ',' << trial << ',' << slot << ',' << variants[id].first << ','
                          << result.decode_ms << std::endl;
            }
        }
    }
}

// Read the same logical matrix without any dot products. Bytes include scales.
// Eight accumulators avoid a single serial dependency across the whole scan.
std::uint64_t checksum(const void* data, std::size_t bytes) {
    auto* p = static_cast<const unsigned char*>(data);
    if (bytes % 64)
        throw std::logic_error("expected whole cache lines");
    std::uint64_t sum[8]{};
    for (std::size_t i = 0; i < bytes; i += 64) {
        std::uint64_t line[8];
        std::memcpy(line, p + i, 64);
        for (int j = 0; j < 8; ++j)
            sum[j] += line[j];
    }
    std::uint64_t total = 0;
    for (auto x : sum)
        total += x;
    return total;
}

void micro(int k, int n, int loops) {
    Tensor w({k, n}), x({1, k}), y({1, n});
    for (std::size_t i = 0; i < w.numel(); ++i)
        w.data<float>()[i] = float(int((i * 37) % 251) - 125);
    for (int i = 0; i < k; ++i)
        x.data<float>()[i] = float(i % 17 - 8);
    PackedMatMulRhs weights[] = {{w, false, layouts[0]}, {w, false, layouts[1]}};
    weights[0].preinterleave_w8a8();
    W8A8Workspace ws(1, k, 128);
    ws.quantize(x);
    for (int read = 0; read < (loops == 1 ? 2 : 1); ++read) {
        for (int trial = -1; trial < 11; ++trial) {
            for (int slot = 0; slot < 2; ++slot) {
                const int id = (trial + slot + 1) % 2;
                const auto& rhs = weights[id];
                const auto start = Clock::now();
                std::uint64_t digest = 0;
                if (read) {
                    const auto scales = std::size_t(k / 128) * n * sizeof(float);
                    const void* codes = id ? static_cast<const void*>(rhs.int4_data())
                                           : static_cast<const void*>(rhs.int8_data());
                    digest =
                        checksum(codes, rhs.size_bytes() - scales) + checksum(rhs.scales(), scales);
                } else {
                    for (int i = 0; i < loops; ++i)
                        ws.project(rhs, y);
                }
                const double elapsed = ms(start) / loops;
                if (!read)
                    digest = checksum(y.data(), y.size_bytes());
                if (trial >= 0)
                    std::cout << (read         ? "read"
                                  : loops == 1 ? "stream"
                                               : "hot")
                              << ',' << trial << ',' << names[id] << ',' << k << ',' << n << ','
                              << rhs.size_bytes() << ',' << elapsed << ',' << digest << '\n';
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    if ((argc == 5 || argc == 6) && std::string(argv[3]) == "verify-append") {
        verify_append(argv[1], argv[2], argv[4], argc == 6 ? argv[5] : nullptr);
    } else if (argc == 7 && std::string(argv[3]) == "score") {
        score_mode(argv[1], argv[2], argv[4], argv[5], argv[6]);
    } else if (argc == 6 && std::string(argv[3]) == "accept") {
        acceptance_timing(argv[1], argv[2], argv[4], argv[5]);
    } else if (argc == 2 && std::string(argv[1]) == "micro") {
        std::cout << "case,trial,mode,k,n,bytes,ms,digest\n";
        micro(128, 64, 30000);
        micro(2048, 49152, 1);
    } else if (argc == 4 && (std::string(argv[3]) == "w8a8" || std::string(argv[3]) == "w4a8")) {
        memory(argv[1], argv[2], std::string(argv[3]) == "w4a8");
    } else if (argc == 6 && std::string(argv[3]) == "finalists") {
        finalists(argv[1],
                  argv[2],
                  {{"w8a8", nullptr},
                   {"g32_head", nullptr},
                   {"g32_selected", argv[4]},
                   {"g64_pinned", argv[5]}});
    } else if (argc >= 5 && std::string(argv[3]) == "rotate") {
        std::vector<std::pair<std::string, const char*>> variants{{"w8a8", nullptr}};
        for (int i = 4; i < argc; ++i)
            variants.emplace_back(std::filesystem::path(argv[i]).stem().string(), argv[i]);
        finalists(argv[1], argv[2], variants);
    } else if ((argc == 6 || argc == 7) && std::string(argv[3]) == "sweep") {
        sweep(argv[1], argv[2], argv[4], argv[5], argc == 7 ? argv[6] : nullptr);
    } else if (argc == 5 && std::string(argv[3]) == "compare") {
        compare(argv[1], argv[2], argv[4]);
    } else
        throw std::invalid_argument(
            "expected micro or model.mpf samples.txt verify-append plan [logits.bin]|accept plan "
            "dir|score plan mode dir|w8a8|w4a8|compare logits.csv|sweep mode directory "
            "[plan]|finalists g32.plan g64.plan|rotate plan...");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
