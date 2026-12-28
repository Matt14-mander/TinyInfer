#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <pdh.h>
#include <powrprof.h>
#endif

using namespace miniprefix;
using namespace tinyinfer::cpu;
namespace {
using Clock = std::chrono::steady_clock;
constexpr int batch = 8, prompt = 256, steps = 40;
using Tokens = std::vector<TokenId>;

// PDH's Processor Frequency is often fixed at the nominal P-state. Scale
// nominal MHz by the uncapped interval performance percentage instead.
// No frequency counter is treated as available without a valid sample.
class Frequency {
#ifdef _WIN32
    PDH_HQUERY query = nullptr;
    struct Core { PDH_HCOUNTER counter; ULONG nominal; };
    std::vector<Core> cores;
#endif
public:
    Frequency() {
#ifdef _WIN32
        DWORD_PTR mask, system;
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        // PROCESSOR_POWER_INFORMATION layout for SDKs without the declaration.
        struct PowerInfo { ULONG Number, MaxMhz, CurrentMhz, MhzLimit, MaxIdleState, CurrentIdleState; };
        std::vector<PowerInfo> power(info.dwNumberOfProcessors);
        if (!GetProcessAffinityMask(GetCurrentProcess(), &mask, &system) ||
            CallNtPowerInformation(ProcessorInformation,nullptr,0,power.data(),
                static_cast<ULONG>(power.size()*sizeof(power[0]))) != 0 ||
            PdhOpenQueryW(nullptr,0,&query) != ERROR_SUCCESS) return;
        for (std::size_t i=0; i<power.size() && i<8*sizeof(mask); ++i) {
            if (!(mask & (DWORD_PTR(1)<<i)) || !power[i].MaxMhz) continue;
            auto path = L"\\Processor Information(0," + std::to_wstring(i) + L")\\% Processor Performance";
            PDH_HCOUNTER c{};
            if (PdhAddEnglishCounterW(query,path.c_str(),0,&c)==ERROR_SUCCESS)
                cores.push_back({c,power[i].MaxMhz});
        }
#endif
    }
    ~Frequency() {
#ifdef _WIN32
        if (query) PdhCloseQuery(query);
#endif
    }
    void begin() {
#ifdef _WIN32
        if (query) PdhCollectQueryData(query);
#endif
    }
    std::pair<double,int> finish() {
        double sum = 0;
        int count = 0;
#ifdef _WIN32
        if (query && PdhCollectQueryData(query)==ERROR_SUCCESS) {
            for (auto c : cores) {
                PDH_FMT_COUNTERVALUE v{};
                if (PdhGetFormattedCounterValue(c.counter,PDH_FMT_DOUBLE|PDH_FMT_NOCAP100,
                    nullptr,&v)==ERROR_SUCCESS && v.CStatus<=1 &&
                    std::isfinite(v.doubleValue) && v.doubleValue>0) {
                    sum += v.doubleValue*c.nominal/100.;
                    ++count;
                }
            }
        }
#endif
        return {count ? sum/count : 0,count};
    }
};

double cpu_ms() {
#ifdef _WIN32
    FILETIME start, stop, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(),&start,&stop,&kernel,&user))
        throw std::runtime_error("process accounting unavailable");
    auto ticks = [](FILETIME t) { return (std::uint64_t(t.dwHighDateTime)<<32) + t.dwLowDateTime; };
    return (ticks(kernel)+ticks(user))/10000.;
#else
    return 1000.*std::clock()/CLOCKS_PER_SEC;
#endif
}

struct Session {
    std::shared_ptr<ThreadPool> pool;
    std::shared_ptr<DecodeBatchProfile> trace = std::make_shared<DecodeBatchProfile>();
    Engine engine;
    Session(const MpfxDecoder& model, unsigned spin)
        : pool(std::make_shared<ThreadPool>(4,ThreadPolicy::Fixed,CoreAffinity::Unbound,spin)),
          engine(make_paged_quantized_cpu_runner(model,std::make_shared<ProjectionScheduler>(pool),
                 {16,304,0},tinyinfer::default_allocator(),trace),{16,4096,256,297}) {}
};

void run(Session& s, Frequency& frequency, const std::vector<Tokens>& texts,
         int trial, unsigned spin, Tokens& expected) {
    auto& engine = s.engine;
    std::vector<RequestId> ids;
    for (int i=0; i<batch; ++i) {
        ids.push_back(std::to_string(trial)+"-"+std::to_string(i));
        engine.submit({ids.back(),texts[i],{steps+1}});
    }
    Tokens tokens;
    std::ostringstream log;
    std::vector<ThreadPool::DispatchSample> delays;
    for (int step=-1; step<steps; ++step) {
        auto before = engine.runner().decode_batch_stats();
        if (step>=0) {
            s.pool->begin_dispatch_profile(512);
            frequency.begin();
        }
        const auto cpu = cpu_ms();
        const auto begin = Clock::now();
        if (!engine.step() || engine.failed()) throw std::runtime_error("step failed");
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
        const auto used = cpu_ms()-cpu;
        if (step>=0) {
            const auto [mhz, valid] = frequency.finish();
            const auto wake = s.pool->end_dispatch_profile(&delays);
            auto after = engine.runner().decode_batch_stats();
            if (after.batches!=before.batches+1 || after.rows!=before.rows+batch ||
                after.fallbacks!=before.fallbacks || !wake.submissions || wake.submissions!=delays.size() ||
                s.trace->layers.empty()) throw std::runtime_error("missing or truncated batch trace");
            std::sort(delays.begin(),delays.end(),[](auto a,auto b){return a.last_worker_ns<b.last_worker_ns;});
            DecodeProfile total = s.trace->outer;
            for (const auto& layer : s.trace->layers) {
                for (auto field : {&DecodeProfile::norm_ns,&DecodeProfile::qkv_ns,&DecodeProfile::rope_ns,
                         &DecodeProfile::attention_ns,&DecodeProfile::output_ns,&DecodeProfile::up_gate_ns,
                         &DecodeProfile::activation_ns,&DecodeProfile::down_ns,&DecodeProfile::residual_ns,
                         &DecodeProfile::quantize_ns}) total.*field += layer.*field;
            }
            log << trial << ',' << spin << ',' << step << ',' << elapsed << ',' << used << ',';
            if (valid) log << mhz;
            log << ',' << valid << ',' << wake.submissions << ',' << wake.last_worker_ns << ','
                << delays[(delays.size()*95-1)/100].last_worker_ns << ',' << delays.back().last_worker_ns;
            for (auto t : {total.embedding_ns,total.norm_ns,total.residual_ns,total.qkv_ns,total.rope_ns,
                           total.attention_ns,total.output_ns,total.up_gate_ns,total.activation_ns,
                           total.down_ns,total.head_ns,total.validate_ns,total.quantize_ns}) log << ',' << t;
            for (auto n : s.trace->teams) log << ',' << n;
            log << '\n';
        }
        auto events = engine.poll_events();
        if (events.size()!=batch || (step<0 && engine.last_step_stats().prefill_tokens!=batch*prompt))
            throw std::runtime_error("unexpected batch");
        for (int i=0; i<batch; ++i) {
            const auto& e = events[i];
            if (e.request_id!=ids[i] || !e.token_id ||
                (step==steps-1 ? e.finish_reason!=FinishReason::Length : e.finish_reason.has_value()))
                throw std::runtime_error("unexpected output");
            tokens.push_back(*e.token_id);
        }
    }
    if (!engine.idle() || engine.runner().stats().kv_live_blocks)
        throw std::runtime_error("incomplete drain");
    if (expected.empty()) expected=tokens;
    if (tokens!=expected) throw std::runtime_error("different generated tokens");
    std::cout << log.str() << std::flush;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("usage: miniprefix_decode_stability model.mpf samples.txt trials");
    const int trials=std::stoi(argv[3]);
    if (trials<1) throw std::invalid_argument("positive trial count required");
    std::ifstream file(argv[2]);
    Tokens corpus, expected;
    std::vector<std::size_t> starts;
    for (std::string line; std::getline(file,line);) {
        std::istringstream in(line);
        std::string kind,name;
        if (in>>kind>>name && kind=="text") {
            starts.push_back(corpus.size());
            for (TokenId id; in>>id;) corpus.push_back(id);
        }
    }
    if (starts.size()<batch || corpus.size()<prompt) throw std::runtime_error("short corpus");
    std::vector<Tokens> texts(batch);
    for (int i=0;i<batch;++i)
        for (int j=0;j<prompt;++j) texts[i].push_back(corpus[(starts[i]+j)%corpus.size()]);
    auto model = load_mpfx_decoder(argv[1],297,WeightLayout::Int8Panel64,{64,false});
    model.plan.preinterleave_w8a8();
    Frequency frequency;
    Session blocking(model,0), spinning(model,40);
    std::cout << "trial,spin_us,step,elapsed_ns,cpu_ms,mhz,valid_cores,dispatches,wake_sum_ns,"
                 "wake_p95_ns,wake_max_ns,embedding,norm,residual,qkv,rope,attention,output,up_gate,"
                 "activation,down,head,validate,quantize,tq,tk,tv,to,tup,tgate,td,tlm\n";
    for (int trial=0;trial<trials;++trial) {
        for (int pass=0; pass<2; ++pass) {
            const bool spin=(trial+pass)%2;
            run(spin ? spinning : blocking,frequency,texts,trial,spin ? 40 : 0,expected);
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
