#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>

#include <pdh.h>
#include <pdhmsg.h>
#include <powrprof.h>
#endif

using namespace miniprefix;
using namespace tinyinfer::cpu;
namespace {
using Clock = std::chrono::steady_clock;
constexpr int batch = 8, prompt = 256, steps = 40;
using Tokens = std::vector<TokenId>;

// Count context switches across this process. A separate query keeps expensive
// thread enumeration out of the frequency interval and the timed step.
class Switches {
#ifdef _WIN32
    PDH_HQUERY query{};
    // One caller plus three workers in each of the two resident pools.
    struct Thread {
        PDH_HCOUNTER pid{}, changes{};
    };
    std::array<Thread, 7> threads{};
    static std::optional<std::uint64_t> raw(PDH_HCOUNTER counter) {
        PDH_RAW_COUNTER value{};
        if (!counter || PdhGetRawCounterValue(counter, nullptr, &value) != ERROR_SUCCESS ||
            value.CStatus > 1 || value.FirstValue < 0)
            return {};
        return static_cast<std::uint64_t>(value.FirstValue);
    }
#endif
public:
    Switches() {
#ifdef _WIN32
        if (PdhOpenQueryW(nullptr, 0, &query) == ERROR_SUCCESS) {
            wchar_t name[MAX_PATH];
            const auto n = GetModuleFileNameW(nullptr, name, MAX_PATH);
            if (!n || n >= MAX_PATH)
                return;
            const auto stem = std::filesystem::path(name).stem().wstring();
            for (std::size_t i = 0; i < threads.size(); ++i) {
                auto path = L"\\Thread(" + stem + L"/" + std::to_wstring(i) + L")\\";
                PdhAddEnglishCounterW(query, (path + L"ID Process").c_str(), 0, &threads[i].pid);
                PdhAddEnglishCounterW(
                    query, (path + L"Context Switches/sec").c_str(), 0, &threads[i].changes);
            }
        }
#endif
    }
    ~Switches() {
#ifdef _WIN32
        if (query)
            PdhCloseQuery(query);
#endif
    }
    std::optional<std::uint64_t> sample() {
        std::uint64_t total = 0;
        unsigned count = 0;
#ifdef _WIN32
        if (!query || PdhCollectQueryData(query) != ERROR_SUCCESS)
            return {};
        for (const auto& thread : threads) {
            const auto n = raw(thread.changes);
            if (!n || raw(thread.pid) != GetCurrentProcessId())
                return {};
            total += *n;
            ++count;
        }
#elif defined(__linux__)
        for (const auto& task : std::filesystem::directory_iterator("/proc/self/task")) {
            std::ifstream file(task.path() / "status");
            for (std::string line; std::getline(file, line);) {
                std::istringstream in(line);
                std::string key;
                std::uint64_t n;
                if (in >> key >> n &&
                    (key == "voluntary_ctxt_switches:" || key == "nonvoluntary_ctxt_switches:")) {
                    total += n;
                    ++count;
                }
            }
        }
#endif
        if (!count)
            return {};
        return total;
    }
};

// PDH's Processor Frequency is often fixed at the nominal P-state. Scale
// nominal MHz by the uncapped interval performance percentage instead.
// No frequency counter is treated as available without a valid sample.
class Frequency {
#ifdef _WIN32
    PDH_HQUERY query = nullptr;
    struct Core {
        PDH_HCOUNTER counter, limit, flags;
        ULONG nominal;
    };
    std::vector<Core> cores;
#endif
public:
    Frequency() {
#ifdef _WIN32
        DWORD_PTR mask, system;
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        // PROCESSOR_POWER_INFORMATION layout for SDKs without the declaration.
        struct PowerInfo {
            ULONG Number, MaxMhz, CurrentMhz, MhzLimit, MaxIdleState, CurrentIdleState;
        };
        std::vector<PowerInfo> power(info.dwNumberOfProcessors);
        if (!GetProcessAffinityMask(GetCurrentProcess(), &mask, &system) ||
            CallNtPowerInformation(ProcessorInformation,
                                   nullptr,
                                   0,
                                   power.data(),
                                   static_cast<ULONG>(power.size() * sizeof(power[0]))) != 0 ||
            PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS)
            return;
        for (std::size_t i = 0; i < power.size() && i < 8 * sizeof(mask); ++i) {
            if (!(mask & (DWORD_PTR(1) << i)) || !power[i].MaxMhz)
                continue;
            auto path = L"\\Processor Information(0," + std::to_wstring(i) + L")\\";
            Core core{nullptr, nullptr, nullptr, power[i].MaxMhz};
            PdhAddEnglishCounterW(
                query, (path + L"% Processor Performance").c_str(), 0, &core.counter);
            PdhAddEnglishCounterW(query, (path + L"% Performance Limit").c_str(), 0, &core.limit);
            PdhAddEnglishCounterW(
                query, (path + L"Performance Limit Flags").c_str(), 0, &core.flags);
            cores.push_back(core);
        }
#endif
    }
    ~Frequency() {
#ifdef _WIN32
        if (query)
            PdhCloseQuery(query);
#endif
    }
    void begin() {
#ifdef _WIN32
        if (query)
            PdhCollectQueryData(query);
#endif
    }
    std::optional<double> limit;
    std::optional<unsigned> flags;
    std::pair<double, int> finish() {
        limit.reset();
        flags.reset();
        double sum = 0;
        int count = 0;
#ifdef _WIN32
        if (query && PdhCollectQueryData(query) == ERROR_SUCCESS) {
            for (auto c : cores) {
                PDH_FMT_COUNTERVALUE v{};
                auto valid = [&](PDH_HCOUNTER counter) {
                    return counter &&
                           PdhGetFormattedCounterValue(
                               counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr, &v) ==
                               ERROR_SUCCESS &&
                           v.CStatus <= 1 && std::isfinite(v.doubleValue);
                };
                if (valid(c.limit))
                    limit = std::min(limit.value_or(v.doubleValue), v.doubleValue);
                if (valid(c.flags))
                    flags = flags.value_or(0) | static_cast<unsigned>(v.doubleValue);
                if (valid(c.counter) && v.doubleValue > 0) {
                    sum += v.doubleValue * c.nominal / 100.;
                    ++count;
                }
            }
        }
#endif
        return {count ? sum / count : 0, count};
    }
};

double cpu_ms() {
#ifdef _WIN32
    FILETIME start, stop, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &start, &stop, &kernel, &user))
        throw std::runtime_error("process accounting unavailable");
    auto ticks = [](FILETIME t) {
        return (std::uint64_t(t.dwHighDateTime) << 32) + t.dwLowDateTime;
    };
    return (ticks(kernel) + ticks(user)) / 10000.;
#else
    return 1000. * std::clock() / CLOCKS_PER_SEC;
#endif
}

struct Session {
    std::shared_ptr<ThreadPool> pool;
    std::shared_ptr<DecodeBatchProfile> trace = std::make_shared<DecodeBatchProfile>();
    Engine engine;
    Session(const MpfxDecoder& model, unsigned spin, bool adaptive = false)
        : pool(std::make_shared<ThreadPool>(4,
                                            ThreadPolicy::Fixed,
                                            CoreAffinity::Unbound,
                                            spin,
                                            adaptive ? SpinPolicy::LoadAware : SpinPolicy::Fixed)),
          engine(make_paged_quantized_cpu_runner(model,
                                                 std::make_shared<ProjectionScheduler>(pool),
                                                 {16, 304, 0},
                                                 tinyinfer::default_allocator(),
                                                 trace),
                 {16, 4096, 256, 297}) {}
};

void run(Session& s,
         Frequency& frequency,
         const std::vector<Tokens>& texts,
         int trial,
         unsigned spin,
         Tokens& expected) {
    auto& engine = s.engine;
    Switches switches;
    std::vector<RequestId> ids;
    for (int i = 0; i < batch; ++i) {
        ids.push_back(std::to_string(trial) + "-" + std::to_string(i));
        engine.submit({ids.back(), texts[i], {steps + 1}});
    }
    Tokens tokens;
    std::ostringstream log;
    std::vector<ThreadPool::DispatchSample> delays;
    for (int step = -1; step < steps; ++step) {
        auto before = engine.runner().decode_batch_stats();
        std::optional<std::uint64_t> initial;
        if (step >= 0) {
            initial = switches.sample();
            s.pool->begin_dispatch_profile(512);
            frequency.begin();
        }
        const auto cpu = cpu_ms();
        const auto begin = Clock::now();
        if (!engine.step() || engine.failed())
            throw std::runtime_error("step failed");
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
        const auto used = cpu_ms() - cpu;
        if (step >= 0) {
            const auto [mhz, valid] = frequency.finish();
            const auto wake = s.pool->end_dispatch_profile(&delays);
            auto after = engine.runner().decode_batch_stats();
            if (after.batches != before.batches + 1 || after.rows != before.rows + batch ||
                after.fallbacks != before.fallbacks || !wake.submissions ||
                wake.submissions != delays.size() || s.trace->layers.empty())
                throw std::runtime_error("missing or truncated batch trace");
            std::sort(delays.begin(), delays.end(), [](auto a, auto b) {
                return a.last_worker_ns < b.last_worker_ns;
            });
            DecodeProfile total = s.trace->outer;
            for (const auto& layer : s.trace->layers) {
                for (auto field : {&DecodeProfile::norm_ns,
                                   &DecodeProfile::qkv_ns,
                                   &DecodeProfile::rope_ns,
                                   &DecodeProfile::attention_ns,
                                   &DecodeProfile::output_ns,
                                   &DecodeProfile::up_gate_ns,
                                   &DecodeProfile::activation_ns,
                                   &DecodeProfile::down_ns,
                                   &DecodeProfile::residual_ns,
                                   &DecodeProfile::quantize_ns})
                    total.*field += layer.*field;
            }
            log << trial << ',' << spin << ',' << step << ',' << elapsed << ',' << used << ',';
            if (valid)
                log << mhz;
            log << ',' << valid << ',' << wake.submissions << ',' << wake.last_worker_ns << ','
                << delays[(delays.size() * 95 - 1) / 100].last_worker_ns << ','
                << delays.back().last_worker_ns;
            for (auto t : {total.embedding_ns,
                           total.norm_ns,
                           total.residual_ns,
                           total.qkv_ns,
                           total.rope_ns,
                           total.attention_ns,
                           total.output_ns,
                           total.up_gate_ns,
                           total.activation_ns,
                           total.down_ns,
                           total.head_ns,
                           total.validate_ns,
                           total.quantize_ns})
                log << ',' << t;
            for (auto n : s.trace->teams)
                log << ',' << n;
            auto final = switches.sample();
            log << ',';
            if (initial && final && *final >= *initial)
                log << *final - *initial;
            log << ',' << wake.cpu_samples << ',' << wake.migrations << ',';
            if (frequency.limit)
                log << *frequency.limit;
            log << ',';
            if (frequency.flags)
                log << *frequency.flags;
            log << ',' << wake.worker_budget_us << ',' << wake.worker_tasks << ','
                << s.trace->layers.front().attention_threads << '\n';
        }
        auto events = engine.poll_events();
        if (events.size() != batch ||
            (step < 0 && engine.last_step_stats().prefill_tokens != batch * prompt))
            throw std::runtime_error("unexpected batch");
        for (int i = 0; i < batch; ++i) {
            const auto& e = events[i];
            if (e.request_id != ids[i] || !e.token_id ||
                (step == steps - 1 ? e.finish_reason != FinishReason::Length
                                   : e.finish_reason.has_value()))
                throw std::runtime_error("unexpected output");
            tokens.push_back(*e.token_id);
        }
    }
    if (!engine.idle() || engine.runner().stats().kv_live_blocks)
        throw std::runtime_error("incomplete drain");
    if (expected.empty())
        expected = tokens;
    if (tokens != expected)
        throw std::runtime_error("different generated tokens");
    std::cout << log.str() << std::flush;
}
} // namespace

int main(int argc, char** argv) try {
    const bool adaptive = argc == 5 && std::string(argv[4]) == "adaptive";
    if (argc != 4 && !adaptive)
        throw std::invalid_argument(
            "usage: miniprefix_decode_stability model.mpf samples.txt trials [adaptive]");
    const int trials = std::stoi(argv[3]);
    if (trials < 1)
        throw std::invalid_argument("positive trial count required");
    std::ifstream file(argv[2]);
    Tokens corpus, expected;
    std::vector<std::size_t> starts;
    for (std::string line; std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        if (in >> kind >> name && kind == "text") {
            starts.push_back(corpus.size());
            for (TokenId id; in >> id;)
                corpus.push_back(id);
        }
    }
    if (starts.size() < batch || corpus.size() < prompt)
        throw std::runtime_error("short corpus");
    std::vector<Tokens> texts(batch);
    for (int i = 0; i < batch; ++i)
        for (int j = 0; j < prompt; ++j)
            texts[i].push_back(corpus[(starts[i] + j) % corpus.size()]);
    auto model = load_mpfx_decoder(argv[1], 297, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    Frequency frequency;
    const unsigned cap = adaptive ? 8 : 40;
    Session blocking(model, 0), spinning(model, cap, adaptive);
    std::cout
        << "trial,spin_us,step,elapsed_ns,cpu_ms,mhz,valid_cores,dispatches,wake_sum_ns,"
           "wake_p95_ns,wake_max_ns,embedding,norm,residual,qkv,rope,attention,output,up_gate,"
           "activation,down,head,validate,quantize,tq,tk,tv,to,tup,tgate,td,tlm,"
           "context_switches,cpu_samples,migrations,limit_pct,limit_flags,budget_us,worker_tasks,"
           "attention_team\n";
    for (int trial = 0; trial < trials; ++trial) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool spin = (trial + pass) % 2;
            run(spin ? spinning : blocking, frequency, texts, trial, spin ? cap : 0, expected);
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
