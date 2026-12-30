#include "worker_config.h"

#include <charconv>
#include <cstdlib>
#include <iterator>
#include <map>
#include <stdexcept>

namespace miniprefix::worker {
namespace {
using tinyinfer::cpu::CoreAffinity;
using Options = std::map<std::string_view, std::string_view>;

std::optional<std::string> setting(const char* name) {
#ifdef _MSC_VER
    char* buffer = nullptr;
    if (_dupenv_s(&buffer, nullptr, name) != 0)
        throw std::runtime_error(std::string("failed to read ") + name);
    std::unique_ptr<char, decltype(&std::free)> value(buffer, std::free);
    if (value)
        return std::string(value.get());
#else
    if (const char* value = std::getenv(name))
        return std::string(value);
#endif
    return std::nullopt;
}

// Translate the old positional prefix once. Both interfaces use the same validators.
Options collect(const std::vector<std::string_view>& args) {
    constexpr std::string_view legacy[] = {"--model",
                                           "--backend",
                                           "--context",
                                           "--batch-size",
                                           "--token-budget",
                                           "--chunk-size",
                                           "--block-tokens",
                                           "--kv-blocks",
                                           "--prefix-cache-blocks",
                                           "--max-waiting-requests",
                                           "--max-event-slots",
                                           "--history-capacity",
                                           "--history-ttl-ms",
                                           "--dense-kv-bytes"};
    Options options;
    auto named = [](std::string_view arg) { return arg.substr(0, 2) == "--"; };
    std::size_t i = 0;
    for (; i < args.size() && !named(args[i]); ++i) {
        if (i == std::size(legacy))
            throw std::invalid_argument("too many positional arguments");
        options.emplace(legacy[i], args[i]);
    }
    if (i && i < 3)
        throw std::invalid_argument("positional arguments require MODEL BACKEND CONTEXT");
    while (i < args.size()) {
        const auto arg = args[i++];
        if (!named(arg))
            throw std::invalid_argument("unexpected argument: " + std::string(arg));
        const auto equal = arg.find('=');
        const auto key = arg.substr(0, equal);
        std::string_view value;
        if (key == "--cuda-graphs") {
            if (equal != arg.npos)
                throw std::invalid_argument("--cuda-graphs takes no value");
            value = "1";
        } else if (equal != arg.npos) {
            value = arg.substr(equal + 1);
        } else if (i < args.size() && !named(args[i])) {
            value = args[i++];
        } else {
            throw std::invalid_argument("missing value for " + std::string(key));
        }
        if (!options.emplace(key, value).second)
            throw std::invalid_argument("duplicate option: " + std::string(key));
    }
    return options;
}

std::optional<std::string_view> take(Options& options, std::string_view key) {
    auto node = options.extract(key);
    if (node.empty())
        return std::nullopt;
    if (node.mapped().empty())
        throw std::invalid_argument("empty value for " + std::string(key));
    return node.mapped();
}

template <typename T>
T number(std::string_view name, std::string_view value, bool allow_zero = false) {
    T result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value.front() == '-' ||
        (!allow_zero && !result)) {
        const char* range = allow_zero ? "a nonnegative integer" : "a positive integer";
        throw std::invalid_argument(std::string(name) + " requires " + range);
    }
    return result;
}

bool flag(const char* name, const std::optional<std::string>& value) {
    if (!value || *value == "0")
        return false;
    if (*value == "1")
        return true;
    throw std::invalid_argument(std::string(name) + " requires 0 or 1");
}

void latency(Options& options, const Environment& env, EngineConfig& engine) {
    auto target = take(options, "--decode-target-us");
    auto policy = take(options, "--latency-policy");
    // A named scheduling choice replaces all three inherited settings together.
    const bool legacy = !target && !policy;
    if (legacy) {
        if (env.decode_target_us)
            target = *env.decode_target_us;
        const bool joint = flag("MINIPREFIX_JOINT_LATENCY", env.joint_latency);
        const bool automatic = flag("MINIPREFIX_AUTO_LATENCY", env.auto_latency);
        if (joint && automatic)
            throw std::invalid_argument("choose either automatic or manual joint latency");
        if (joint || automatic)
            policy = joint ? "joint" : "auto";
    }
    if (target) {
        const char* name = legacy ? "MINIPREFIX_DECODE_TARGET_US" : "--decode-target-us";
        engine.decode_target_us = number<std::uint32_t>(name, *target, true);
    }
    const auto mode = policy.value_or(engine.decode_target_us ? "dynamic" : "fixed");
    if (mode != "fixed" && mode != "dynamic" && mode != "joint" && mode != "auto")
        throw std::invalid_argument("--latency-policy requires fixed|dynamic|joint|auto");
    if (mode == "fixed" && engine.decode_target_us)
        throw std::invalid_argument("fixed scheduling requires a zero target");
    if (mode != "fixed" && !engine.decode_target_us)
        throw std::invalid_argument(
            "dynamic, joint and auto require a positive --decode-target-us");
    engine.joint_latency = mode == "joint";
    engine.auto_latency = mode == "auto";
}

CoreAffinity affinity(std::string_view name) {
    if (name == "unbound")
        return CoreAffinity::Unbound;
    if (name == "performance")
        return CoreAffinity::Performance;
    if (name == "efficiency")
        return CoreAffinity::Efficiency;
    if (name == "performance-first")
        return CoreAffinity::PerformanceFirst;
    throw std::invalid_argument(
        "--affinity requires unbound|performance|efficiency|performance-first");
}
} // namespace

Environment Environment::current() {
    return {setting("MINIPREFIX_CPU_POLICY"),
            setting("MINIPREFIX_DECODE_TARGET_US"),
            setting("MINIPREFIX_JOINT_LATENCY"),
            setting("MINIPREFIX_AUTO_LATENCY")};
}

std::shared_ptr<tinyinfer::cpu::ThreadPool> CpuOptions::make_pool() const {
    using namespace tinyinfer::cpu;
    return std::make_shared<ThreadPool>(threads,
                                        ThreadPolicy::Fixed,
                                        affinity,
                                        adaptive ? 8 : 0,
                                        adaptive ? SpinPolicy::LoadAware : SpinPolicy::Fixed);
}

WorkerConfig parse(const std::vector<std::string_view>& args, const Environment& env) {
    auto options = collect(args);
    WorkerConfig config;
    auto model = take(options, "--model");
    if (!model)
        throw std::invalid_argument("missing --model (see --help)");
    config.model = *model;
    if (auto backend = take(options, "--backend"))
        config.backend = *backend;
    const bool quantized = config.backend == "cpu-w8a8" || config.backend == "cpu-w8a8-paged";
    const bool cuda =
        config.backend == "cuda" || config.backend == "cuda-fp16" || config.backend == "cuda-bf16";
    if (!quantized && !cuda && config.backend != "cpu")
        throw std::invalid_argument("unknown --backend: " + config.backend);

    auto integer = [&](std::string_view key, auto& field, bool zero = false) {
        if (auto value = take(options, key))
            field = number<int>(key, *value, zero);
    };
    auto& engine = config.engine;
    integer("--context", engine.context);
    integer("--batch-size", engine.max_batch_size);
    integer("--token-budget", engine.token_budget);
    integer("--chunk-size", engine.prefill_chunk);
    integer("--max-waiting-requests", engine.max_waiting_requests);
    integer("--max-event-slots", engine.max_event_slots);
    integer("--history-capacity", engine.history_capacity, true);
    integer("--history-ttl-ms", engine.history_ttl_ms, true);
    latency(options, env, engine);

    auto& kv = config.kv;
    integer("--block-tokens", kv.block_tokens);
    integer("--kv-blocks", kv.max_blocks);
    integer("--prefix-cache-blocks", kv.prefix_cache_blocks, true);
    if (kv.prefix_cache_blocks > kv.max_blocks)
        throw std::invalid_argument("--prefix-cache-blocks exceeds --kv-blocks");
    if (auto bytes = take(options, "--dense-kv-bytes")) {
        if (config.backend != "cpu-w8a8")
            throw std::invalid_argument("--dense-kv-bytes requires cpu-w8a8");
        config.dense_kv_bytes = number<std::size_t>("--dense-kv-bytes", *bytes, true);
    }
    if (config.backend == "cpu-w8a8" &&
        (kv.prefix_cache_blocks || kv.block_tokens != KvCacheConfig{}.block_tokens ||
         kv.max_blocks != KvCacheConfig{}.max_blocks))
        throw std::invalid_argument("cpu-w8a8 uses dense KV; paged options unsupported");

    config.cuda_graphs = take(options, "--cuda-graphs").has_value();
    if (config.cuda_graphs && !cuda)
        throw std::invalid_argument("--cuda-graphs requires a CUDA backend");
    if (cuda && (options.count("--threads") || options.count("--affinity") ||
                 options.count("--cpu-policy")))
        throw std::invalid_argument("--threads, --affinity and --cpu-policy require a CPU backend");

    // Keep the original serial FP32 and four-thread quantized defaults.
    config.cpu.threads = quantized ? 4 : 1;
    integer("--threads", config.cpu.threads);
    // Each lane reserves storage and creates an OS thread. Catch accidental huge
    // values (e.g. a byte budget passed as a thread count) before allocating.
    if (config.cpu.threads > 1024)
        throw std::invalid_argument("--threads exceeds the Worker limit of 1024");
    if (auto value = take(options, "--affinity"))
        config.cpu.affinity = affinity(*value);
    auto policy = take(options, "--cpu-policy");
    if (!policy && quantized && env.cpu_policy)
        policy = *env.cpu_policy;
    if (policy && *policy != "blocking" && *policy != "adaptive")
        throw std::invalid_argument("--cpu-policy requires blocking or adaptive");
    config.cpu.adaptive = policy && *policy == "adaptive";
    if (!options.empty())
        throw std::invalid_argument("unknown option: " + std::string(options.begin()->first));
    return config;
}

const char* usage() {
    return R"(Usage: miniprefix_worker --model FILE [options]
  --backend cpu|cpu-w8a8|cpu-w8a8-paged (default cpu)
  --context N  --batch-size N  --token-budget N  --chunk-size N  (512, 2, 32, 16)
  --block-tokens N  --kv-blocks N  --prefix-cache-blocks N  (16, 128, 0)
  --dense-kv-bytes N  (cpu-w8a8 only)
  --max-waiting-requests N  --max-event-slots N  (1024, 65536)
  --history-capacity N  --history-ttl-ms N  (4096, 300000)
  --latency-policy fixed|dynamic|joint|auto  --decode-target-us N
    Fixed by default. A positive target enables dynamic unless joint or auto is selected.
CPU only:
  --threads N  (1..1024 including caller, defaults to 1 for cpu and 4 for W8A8)
  --affinity unbound|performance|efficiency|performance-first  (default unbound)
  --cpu-policy blocking|adaptive  (default blocking)
Additional options for miniprefix_cuda_worker:
  --backend cuda|cuda-fp16|cuda-bf16  [--cuda-graphs]
Legacy MODEL BACKEND CONTEXT positional arguments are still accepted.
)";
}

} // namespace miniprefix::worker
