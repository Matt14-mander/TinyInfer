// Isolate Prefill at the synchronous runner boundary. Both arms use the
// same batch Decode path, pinned pool, inputs and greedy token selection.
#include "miniprefix/quantized_cpu_runner.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

using namespace miniprefix;
using namespace tinyinfer::cpu;
namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<TokenId>;
using Rows = std::vector<std::vector<float>>;
constexpr int steps = 4;

double cpu_ms() {
#ifdef _WIN32
    FILETIME a, b, k, u;
    if (!GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u))
        throw std::runtime_error("CPU clock");
    auto ticks = [](FILETIME t) {
        return (std::uint64_t(t.dwHighDateTime) << 32) + t.dwLowDateTime;
    };
    return (ticks(k) + ticks(u)) / 10000.;
#else
    return 1000. * std::clock() / CLOCKS_PER_SEC;
#endif
}

// Tensor allocations on the runner thread only, excluding immutable model,
// standard containers and the benchmark's retained comparison outputs.
struct Memory final : tinyinfer::Allocator {
    std::size_t live = 0, peak = 0;
    std::string_view name() const noexcept override {
        return "prefill-meter";
    }
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        auto* p = tinyinfer::default_allocator()->allocate(bytes, alignment);
        live += bytes;
        peak = std::max(peak, live);
        return p;
    }
    void deallocate(void* p, std::size_t bytes, std::size_t alignment) noexcept override {
        live -= bytes;
        tinyinfer::default_allocator()->deallocate(p, bytes, alignment);
    }
};

struct Shape {
    int batch, length, percent;
    bool ragged = false;
};
struct Sample {
    std::vector<Rows> outputs;
    std::string line;
};

void accumulate(DecodeProfile& dst, const DecodeProfile& src) {
    for (auto field : {&DecodeProfile::embedding_ns,
                       &DecodeProfile::norm_ns,
                       &DecodeProfile::qkv_ns,
                       &DecodeProfile::kv_write_ns,
                       &DecodeProfile::rope_ns,
                       &DecodeProfile::attention_ns,
                       &DecodeProfile::output_ns,
                       &DecodeProfile::up_gate_ns,
                       &DecodeProfile::activation_ns,
                       &DecodeProfile::down_ns,
                       &DecodeProfile::residual_ns,
                       &DecodeProfile::head_ns,
                       &DecodeProfile::validate_ns,
                       &DecodeProfile::quantize_ns,
                       &DecodeProfile::softmax_ns})
        dst.*field += src.*field;
}

Sample run(const MpfxDecoder& model,
           const std::shared_ptr<ProjectionScheduler>& scheduler,
           const std::vector<Tokens>& texts,
           Shape shape,
           bool paged,
           bool packed,
           int trial,
           bool compare,
           bool operators) {
    const bool parallel = compare ? operators || packed : default_prefill_policy.parallel_attention;
    const bool optimize = compare ? operators && packed : default_prefill_policy.optimize_operators;
    const bool profile = trial < 0;
    const int n = shape.batch, hit = shape.length * shape.percent / 100;
    auto mem = std::make_shared<Memory>();
    auto batch = profile ? std::make_shared<DecodeBatchProfile>() : nullptr;
    auto single = profile ? std::make_shared<DecodeProfile>() : nullptr;
    const auto blocks = static_cast<int>((model.plan.context_limit() + 15) / 16);
    // Historical operator and attention comparisons must not include joint dispatch.
    const auto dispatch = compare ? PrefillDispatch::Separate : default_prefill_policy.dispatch;
    auto runner =
        paged ? make_paged_quantized_cpu_runner(model,
                                                scheduler,
                                                {16, n * blocks + (hit + 15) / 16, (hit + 15) / 16},
                                                mem,
                                                batch,
                                                single,
                                                parallel,
                                                optimize,
                                                default_prefill_policy.ffn_tile,
                                                dispatch)
              : make_quantized_cpu_runner(
                    model, scheduler, {SIZE_MAX, mem}, batch, single, parallel, optimize, dispatch);
    runner->set_cost_timing(profile);
    Tokens seed(texts[0].begin(), texts[0].begin() + hit);
    if (paged && hit) {
        runner->create("seed");
        runner->append("seed", seed);
        runner->cache_prefix("seed");
        runner->release("seed");
    }
    std::vector<BatchInput> inputs;
    std::vector<DecodeInput> next;
    std::size_t work = 0;
    for (int i = 0; i < n; ++i) {
        const auto id = std::to_string(i);
        runner->create(id);
        int len = shape.ragged ? shape.length >> (i % 4) : shape.length;
        const auto& text = texts[i];
        if (len <= hit || len > int(text.size()))
            throw std::runtime_error("invalid shape");
        Tokens prompt(text.begin(), text.begin() + len);
        std::copy(seed.begin(), seed.end(), prompt.begin());
        if (hit) {
            if (!paged)
                runner->append(id, seed);
            else if (runner->reuse_prefix(id, prompt) != std::size_t(hit))
                throw std::runtime_error("prefix miss");
        }
        inputs.push_back({id, Tokens(prompt.begin() + hit, prompt.end())});
        next.push_back({id, 0});
        work += len - hit;
    }
    Sample sample;
    sample.outputs.resize(steps + 1);
    auto& first = sample.outputs[0];
    first.reserve(n);
    std::vector<double> ttft(n);
    DecodeProfile timing;
    const auto before = runner->stats();
    const auto base = mem->live;
    mem->peak = base;
    auto select = [&](int i, const Rows& rows) {
        const auto& row = rows.at(i);
        next[i].token = static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin());
    };
    const auto initial = cpu_ms();
    const auto start = Clock::now();
    auto elapsed = [&] {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    if ((packed || compare) && n > 1) {
        auto rows = runner->append_batch(inputs);
        if (!rows)
            throw std::runtime_error("packed fallback");
        first = std::move(*rows);
        for (int i = 0; i < n; ++i)
            select(i, first);
        std::fill(ttft.begin(), ttft.end(), elapsed());
    } else {
        for (int i = 0; i < n; ++i) {
            auto result =
                runner->append_scheduled(inputs[i].id, inputs[i].tokens, SchedulePhase::Prefill);
            first.emplace_back(std::get<std::vector<float>>(std::move(result)));
            select(i, first);
            ttft[i] = elapsed();
            if (profile)
                accumulate(timing, *single);
        }
    }
    const auto prefill = ttft.back(), pre_cpu = cpu_ms() - initial;
    if (profile && (packed || compare) && n > 1) {
        accumulate(timing, batch->outer);
        for (const auto& layer : batch->layers) {
            accumulate(timing, layer);
            timing.attention_threads = std::max(timing.attention_threads, layer.attention_threads);
        }
        if (compare && (timing.attention_threads > 1) != parallel)
            throw std::runtime_error("unexpected prefill team");
    }
    const auto stats = runner->stats();
    const auto costs = runner->cost_stats();
    if (stats.forward_tokens - before.forward_tokens != work ||
        stats.prefix_reused_tokens != std::size_t(paged ? n * hit : 0) ||
        costs.cow_pages != std::size_t(paged && hit % 16 ? n : 0) ||
        runner->prefill_batch_stats().prefill_batches != std::size_t((packed || compare) && n > 1))
        throw std::runtime_error("prefill accounting mismatch");
    const auto peak = mem->peak, retained = mem->live - base;
    const auto decode_cpu = cpu_ms();
    const auto decode_start = elapsed();
    for (int s = 1; s <= steps; ++s) {
        auto& out = sample.outputs[s];
        if (n > 1) {
            auto rows = runner->append_decode_batch(next);
            if (!rows)
                throw std::runtime_error("decode fallback");
            out = std::move(*rows);
        } else
            out.push_back(runner->append(next[0].id, {next[0].token}));
        for (int i = 0; i < n; ++i)
            select(i, out);
    }
    const auto decode = elapsed() - decode_start, cpu = cpu_ms() - decode_cpu;
    std::ostringstream line;
    line.precision(12);
    line << n << ',' << shape.length << ',' << shape.percent << ',' << hit << ',' << shape.ragged
         << ',' << (paged ? "paged" : "dense") << ',' << trial << ','
         << (compare ? (packed ? (operators ? "optimized" : "parallel") : "baseline")
                     : (packed ? "batch" : "serial"))
         << ',' << work << ',' << prefill << ',' << pre_cpu << ',' << decode << ',' << cpu << ','
         << steps << ',' << stats.kv_reserved_bytes << ',' << base << ',' << peak << ',' << retained
         << ',' << costs.cow_pages << ',' << costs.cow_copy_ns;
    for (auto v : {timing.embedding_ns,
                   timing.norm_ns,
                   timing.qkv_ns,
                   timing.kv_write_ns,
                   timing.rope_ns,
                   timing.attention_ns,
                   timing.output_ns,
                   timing.up_gate_ns,
                   timing.activation_ns,
                   timing.down_ns,
                   timing.residual_ns,
                   timing.head_ns,
                   timing.validate_ns,
                   timing.quantize_ns,
                   timing.softmax_ns})
        line << ',' << v;
    line << ',';
    for (int i = 0; i < n; ++i)
        line << (i ? " " : "") << ttft[i];
    if (compare)
        line << ',' << (profile ? timing.attention_threads : 0);
    sample.line = line.str();
    runner->clear();
    if (runner->stats().live_sequences || runner->stats().kv_live_blocks)
        throw std::runtime_error("leaked KV or scratch");
    runner.reset();
    if (mem->live)
        throw std::runtime_error("leaked tensor storage");
    return sample;
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc == 5 ? argv[4] : "";
    const bool operators = mode == "operators" || mode == "operators-tail";
    const bool compare = operators || mode == "attention" || mode == "attention-tail";
    const bool tail = mode == "operators-tail" || mode == "tail" || mode == "attention-tail";
    if (argc != 4 && !tail && !compare)
        throw std::invalid_argument("usage: miniprefix_prefill_bench model.mpf samples.txt repeats "
                                    "[tail|attention|attention-tail|operators|operators-tail]");
    const int repeats = std::stoi(argv[3]);
    if (repeats < 1)
        throw std::invalid_argument("positive repeats required");
    std::ifstream in(argv[2]);
    Tokens corpus;
    std::vector<std::size_t> starts;
    for (std::string line; std::getline(in, line);) {
        std::istringstream stream(line);
        std::string kind, name;
        if (stream >> kind >> name && kind == "text") {
            starts.push_back(corpus.size());
            for (TokenId id; stream >> id;)
                corpus.push_back(id);
        }
    }
    if (starts.size() < 15 || corpus.size() < 256)
        throw std::runtime_error("short corpus");
    std::vector<Tokens> texts(16);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 256; ++j)
            texts[i].push_back(
                corpus[(starts[i % starts.size()] + (i == 15 ? 64 : 0) + j) % corpus.size()]);
    auto model = load_mpfx_decoder(argv[1], 256 + steps, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    auto pool = std::make_shared<ThreadPool>(4);
    auto scheduler = std::make_shared<ProjectionScheduler>(pool);
    std::vector<Shape> cases;
    for (int n : {1, 2, 4, 8, 16})
        cases.push_back({n, 16, 0});
    for (int len : {32, 64, 128, 256})
        cases.push_back({4, len, 0});
    for (int n : {4, 8}) {
        if (n == 8)
            cases.push_back({n, 64, 0});
        for (int pct : {50, 90})
            cases.push_back({n, 64, pct});
    }
    cases.push_back({8, 64, 0, true});
    if (tail)
        cases = {{8, 16, 0}};
    std::cout
        << "batch,length,pct,hit,ragged,kv,trial,mode,tokens,prefill_ms,prefill_cpu_ms,decode_ms,"
           "decode_cpu_ms,steps,kv_bytes,base_bytes,peak_bytes,retained_bytes,cow_pages,cow_ns,"
           "embedding,norm,qkv,kv_write,rope,attention,output,up_gate,activation,down,residual,"
           "head,"
           "validate,quantize,softmax,ttft_ms"
        << (operators ? ",operator_team"
            : compare ? ",profile_team"
                      : "")
        << ",identical\n";
    for (int t = -1; t < repeats; ++t) {
        for (std::size_t j = 0; j < cases.size(); ++j) {
            const auto index = (j + (t + 1) * 7) % cases.size();
            const auto shape = cases[index];
            for (int k = 0; k < 2; ++k) {
                bool paged = (t + 1 + k) % 2, packed = (t + 1 + index + paged) % 2;
                auto a = run(model, scheduler, texts, shape, paged, packed, t, compare, operators);
                auto b = run(model, scheduler, texts, shape, paged, !packed, t, compare, operators);
                for (int step = 0; step <= steps; ++step)
                    for (int i = 0; i < shape.batch; ++i) {
                        const auto& x = a.outputs[step].at(i);
                        const auto& y = b.outputs[step].at(i);
                        if (x.size() != std::size_t(model.plan.vocabulary_size()) ||
                            x.size() != y.size() ||
                            std::memcmp(x.data(), y.data(), x.size() * sizeof(float)))
                            throw std::runtime_error("logits mismatch at step " +
                                                     std::to_string(step));
                    }
                std::cout << a.line << ",1\n" << b.line << ",1\n" << std::flush;
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
