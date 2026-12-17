#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int32_t>;
constexpr DecodeTeams candidate{6,1,1,6,9,9,9,16};
constexpr int candidates[] = {1,2,3,4,6,8,9,12,16};

double us(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double,std::micro>(end-start).count();
}

void wake(ThreadPool& pool) {
    struct alignas(64) Stamp { Clock::time_point value; };
    std::array<Stamp,16> entered;
    std::cout << "team,idle_ms,trial,first_worker_us,last_worker_us,join_us\n";
    for (int idle : {0,2}) {
        for (int trial = -1; trial < 100; ++trial) {
            for (int n : candidates) {
                if (idle) std::this_thread::sleep_for(std::chrono::milliseconds(idle));
                const auto start = Clock::now();
                pool.parallel_for(n, [&](auto i, auto) { entered[i].value = Clock::now(); }, n);
                const auto end = Clock::now();
                const auto workers = std::minmax_element(entered.begin()+1, entered.begin()+n,
                    [](const Stamp& a, const Stamp& b) { return a.value < b.value; });
                if (trial >= 0)
                    std::cout << n << ',' << idle << ',' << trial << ','
                              << (n == 1 ? 0 : us(start,workers.first->value)) << ','
                              << (n == 1 ? 0 : us(start,workers.second->value)) << ',' << us(start,end) << '\n';
            }
        }
    }
}

// Independent read-only streaming calibration, not a hardware DRAM counter.
void bandwidth(ThreadPool& pool) {
    constexpr std::size_t size = 256ULL << 20;
    std::vector<std::uint64_t> data(size/8);
    std::iota(data.begin(),data.end(),std::uint64_t{1});
    std::array<std::uint64_t,16> partial{};
    std::cout << "team,trial,bytes,ms,GB_s\n";
    for (int trial = -1; trial < 9; ++trial) {
        for (int slot = 0; slot < 9; ++slot) {
            const auto n = candidates[(trial+slot+9)%9];
            const auto start = Clock::now();
            pool.parallel_for(n, [&](auto r, auto) {
                const auto first = data.size()/8*r/n*8, last = data.size()/8*(r+1)/n*8;
                std::uint64_t sums[8]{};
                for (auto i = first; i < last; i += 8)
                    for (int j = 0; j < 8; ++j) sums[j] += data[i+j];
                partial[r] = std::accumulate(sums,sums+8,std::uint64_t{});
            }, n);
            const double ms = us(start)/1000;
            if (std::accumulate(partial.begin(),partial.begin()+n,std::uint64_t{}) !=
                std::uint64_t(data.size())*(data.size()+1)/2) throw std::runtime_error("incorrect read checksum");
            if (trial >= 0) std::cout << n << ',' << trial << ',' << size << ',' << ms << ',' << size/ms/1e6 << '\n';
        }
    }
}

void latency() {
    struct alignas(64) Node { std::size_t next; };
    std::mt19937 rng(1053);
    std::cout << "KiB,trial,ns_per_load\n";
    for (int kib : {32,512,4096,16384,32768,65536,135800,262144}) {
        const auto count = kib * 1024 / sizeof(Node);
        std::vector<Node> data(count);
        std::vector<std::size_t> indices(count);
        std::iota(indices.begin(),indices.end(),0);
        std::shuffle(indices.begin(),indices.end(),rng);
        for (std::size_t i = 0; i < count; ++i) data[indices[i]].next = indices[(i+1)%count];
        const auto iters = std::max<std::size_t>(1, 1000000/count)*count;
        std::size_t index = 0;
        for (int trial = -1; trial < 5; ++trial) {
            auto start = Clock::now();
            for (std::size_t i = 0; i < iters; ++i) index = data[index].next;
            const auto ns = us(start)*1000/iters;
            if (index != 0) throw std::runtime_error("broken pointer cycle");
            if (trial >= 0) std::cout << kib << ',' << trial << ',' << ns << '\n';
        }
    }
}

struct Result {
    std::vector<Tensor> logits;
    std::array<double,8> projections{};
    double ms;
};

Result run(DecodeContext& ctx, const Tokens& ids, DecodeTeams teams, bool profile, int steps) {
    ctx.reset();
    ctx.set_decode_teams(teams);
    Result r;
    r.logits.resize(steps+1);
    r.logits[0] = ctx.prefill(Tokens(ids.begin(),ids.begin()+32));
    const auto start = Clock::now();
    for (int s = 0; s < steps; ++s) {
        DecodeProfile p;
        r.logits[s+1] = ctx.decode(ids[32+s], profile ? &p : nullptr);
        if (profile)
            for (std::size_t i = 0; i < teams.size(); ++i)
                r.projections[i] += p.projection_ns[i]/(1e6*steps);
    }
    r.ms = us(start)/(1000*steps);
    return r;
}

void check(const Result& ref, const Result& test) {
    for (std::size_t s = 0; s < ref.logits.size(); ++s) {
        const auto& a = ref.logits[s];
        const auto& b = test.logits[s];
        if (a.shape() != b.shape() || std::memcmp(a.data(),b.data(),a.size_bytes()))
            throw std::runtime_error("logits mismatch at step " + std::to_string(s));
    }
}

void model_bench(const char* model_path, const char* samples, const std::string& mode,
                 const std::shared_ptr<ThreadPool>& pool, int steps) {
    auto model = load_mpfx_decoder(model_path, mode == "probe" ? 160 : 32+steps);
    const auto opt = model.plan.int8_options();
    if (!opt || opt->group_size != 128 || opt->fp32_head)
        throw std::invalid_argument("expected G128 INT8 head");
    model.plan.preinterleave_w8a8();
    auto ctx = model.plan.create_context();
    std::cerr << "layers=" << model.config.layers << " bytes=" << model.plan.packed_weight_bytes()
              << " vnni=" << (ctx.w8a8_kernel() == W8A8Kernel::AvxVnni) << '\n';
    const bool sweep = mode == "sweep";
#ifdef _WIN32
    // Keep load and prefill outside the QPC windows used for external PMU collection.
    if (mode == "probe") {
        std::ifstream stream(samples);
        std::string line, type, name;
        std::getline(stream,line);
        std::istringstream row(line);
        row >> type >> name;
        Tokens ids;
        for (int token; row >> token;) ids.push_back(token);
        if (type != "text" || ids.size() < 96) throw std::runtime_error("missing probe text");
        ctx.set_thread_pool(pool);
        std::array<DWORD,16> tids{};
        pool->parallel_for(16,[&](auto i, auto) { tids[i] = GetCurrentThreadId(); });
        std::cout << "threads";
        for (auto tid : tids) std::cout << ',' << tid;
        std::cout << std::endl;
        for (int pass = 0; pass < 2; ++pass) {
            ctx.reset();
            ctx.set_decode_teams(pass ? candidate : DecodeTeams{});
            ctx.prefill(Tokens(ids.begin(),ids.begin()+32));
            LARGE_INTEGER first{},last{};
            QueryPerformanceCounter(&first);
            for (int i = 32; i < 96; ++i) ctx.decode(ids[i]);
            QueryPerformanceCounter(&last);
            std::cout << (pass ? "manual" : "hybrid") << ',' << first.QuadPart << ',' << last.QuadPart << std::endl;
        }
        return;
    }
#endif
    std::vector<DecodeTeams> variants;
    if (sweep) {
        for (int n : candidates) {
            DecodeTeams team{};
            team.fill(n);
            variants.push_back(team);
        }
    } else {
        std::istringstream in(mode);
        DecodeTeams manual{};
        for (auto& t : manual)
            if (!(in >> t) || t > pool->size()) throw std::invalid_argument("expected 8 team sizes in [0,16]");
        in >> std::ws;
        if (!in.eof()) throw std::invalid_argument("too many team sizes");
        variants = {DecodeTeams{},manual};
    }
    std::cout << "text,trial,slot,policy,decode_ms,query,key,value,output,up,gate,down,head\n";
    std::ifstream input(samples);
    int texts = 0;
    for (std::string line; std::getline(input,line);) {
        std::istringstream row(line);
        std::string type,name;
        row >> type >> name;
        if (type != "text") continue;
        Tokens ids;
        for (int id; row >> id;) ids.push_back(id);
        if (ids.size() < 32+steps) throw std::runtime_error("short text");
        ctx.set_thread_pool(nullptr);
        const auto ref = run(ctx,ids,{},false,steps);
        ctx.set_thread_pool(pool);
        const int count = static_cast<int>(variants.size());
        for (int trial = -1; trial < (sweep ? 3 : 6); ++trial) {
            for (int slot = 0; slot < count; ++slot) {
                const int id = (slot + trial + count + 3*texts) % count;
                auto teams = variants[id];
                const auto result = run(ctx,ids,teams,sweep,steps);
                check(ref,result);
                if (trial < 0) continue;
                std::cout << name << ',' << trial << ',' << slot << ','
                          << (sweep ? std::to_string(teams[0]) : id ? "manual" : "hybrid") << ',' << result.ms;
                for (auto ms : result.projections) {
                    std::cout << ',';
                    if (sweep) std::cout << ms;
                }
                std::cout << std::endl;
            }
        }
        ++texts;
    }
    if (!texts) throw std::runtime_error("missing text samples");
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid);
    if (argc == 2 && std::string(argv[1]) == "wake") wake(*pool);
    else if (argc == 2 && std::string(argv[1]) == "bandwidth") bandwidth(*pool);
    else if (argc == 2 && std::string(argv[1]) == "latency") latency();
    else if (argc == 4 || (argc == 5 && std::string(argv[4]) == "64"))
        model_bench(argv[1],argv[2],argv[3],pool,argc == 5 ? 64 : 8);
    else throw std::invalid_argument("usage: tinyinfer_decode_scaling wake|bandwidth|latency OR model.mpfq samples.txt sweep|probe(Windows)|\"Q K V O Up Gate Down Head\" [64]");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
