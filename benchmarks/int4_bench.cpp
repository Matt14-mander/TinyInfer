#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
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
constexpr const char* names[] = {"w8a8","w4a8"};

double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

MpfxDecoder load(const char* path, int id) {
    auto model = load_mpfx_decoder(path, prompt+steps, layouts[id], {128,false});
    if (!id) model.plan.preinterleave_w8a8();
    return model;
}

std::vector<std::pair<std::string,Tokens>> samples(const char* path) {
    std::ifstream file(path);
    std::vector<std::pair<std::string,Tokens>> texts;
    for (std::string line; std::getline(file,line);) {
        std::istringstream row(line);
        std::string type, name;
        row >> type >> name;
        if (type != "text") continue;
        Tokens ids;
        for (int token; row >> token;) ids.push_back(token);
        if (ids.size() < prompt+steps) throw std::runtime_error("short text");
        texts.emplace_back(name,std::move(ids));
    }
    if (texts.empty()) throw std::runtime_error("missing text samples");
    return texts;
}

std::shared_ptr<ThreadPool> make_pool() {
    return std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound,
                                        40, SpinPolicy::Adaptive);
}

struct Run {
    std::array<Tensor,steps+1> logits;
    double decode_ms;
};

Run run(DecodeContext& ctx, const Tokens& ids, const std::shared_ptr<ThreadPool>& pool) {
    ctx.reset();
    ctx.set_thread_pool(pool);
    ctx.set_decode_teams({6,1,1,6,9,9,9,16});
    ctx.enable_joint_decode(true);
    Run result;
    result.logits[0] = ctx.prefill(Tokens(ids.begin(),ids.begin()+prompt));
    auto start = Clock::now();
    for (int i = 0; i < steps; ++i) result.logits[i+1] = ctx.decode(ids[prompt+i]);
    result.decode_ms = ms(start)/steps;
    return result;
}

void errors(std::ostream& out, const std::string& name, const Run& ref, const Run& test) {
    for (int i = 0; i <= steps; ++i) {
        const auto n = ref.logits[i].numel();
        if (n != test.logits[i].numel()) throw std::runtime_error("vocab size mismatch");
        const auto* a = ref.logits[i].data<float>();
        const auto* b = test.logits[i].data<float>();
        double abs = 0, sq = 0, peak = 0, aa = 0, bb = 0, ab = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const double x = a[j], y = b[j], d = std::abs(x-y);
            if (!std::isfinite(d)) throw std::runtime_error("nonfinite logits");
            abs += d;
            sq += d*d;
            peak = std::max(peak,d);
            aa += x*x;
            bb += y*y;
            ab += x*y;
        }
        if (!aa || !bb) throw std::runtime_error("zero norm logits");
        out << name << ',' << i << ',' << n << ',' << abs/n << ',' << std::sqrt(sq/n) << ','
            << peak << ',' << ab/std::sqrt(aa*bb) << ',' << (std::max_element(a,a+n)-a)
            << ',' << (std::max_element(b,b+n)-b) << '\n';
    }
}

void compare(const char* path, const char* input, const char* report) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(report);
    out << std::setprecision(10) << "text,step,vocab,mae,rmse,max_abs,cosine,w8_top1,w4_top1\n";
    auto w8 = load(path,0), w4 = load(path,1);
    DecodeContext contexts[] = {w8.plan.create_context(),w4.plan.create_context()};
    auto pool = make_pool();
    std::cout << "text,threads,trial,slot,mode,decode_ms\n";
    int text = 0;
    for (const auto& [name, ids] : samples(input)) {
        const Run ref[] = {run(contexts[0],ids,nullptr),run(contexts[1],ids,nullptr)};
        errors(out,name,ref[0],ref[1]);
        for (int trial = -1; trial < 4; ++trial) {
            for (int slot = 0; slot < 2; ++slot) {
                const int id = (trial+slot+text+1)%2;
                const auto result = run(contexts[id],ids,pool);
                for (int i = 0; i <= steps; ++i) {
                    const auto& a = ref[id].logits[i];
                    const auto& b = result.logits[i];
                    if (a.shape()!=b.shape() || std::memcmp(a.data(),b.data(),a.size_bytes()))
                        throw std::runtime_error("parallel mismatch at step " + std::to_string(i));
                }
                if (trial >= 0) std::cout << name << ",16," << trial << ',' << slot << ','
                                          << names[id] << ',' << result.decode_ms << std::endl;
            }
        }
        ++text;
    }
    out.close();
}

void memory(const char* path, const char* input, int id) {
    auto model = load(path,id);
    auto ctx = model.plan.create_context();
    auto pool = make_pool();
    const auto texts = samples(input);
    run(ctx,texts.front().second,pool);
    const auto& c = model.config;
    const auto packed = model.plan.packed_weight_bytes();
    const auto total = packed + sizeof(float)*c.hidden*(std::size_t(c.vocabulary)+2*c.layers+1);
    std::cout << names[id] << ',' << packed << ',' << total << ',' << ctx.w8a8_workspace_bytes()
              << ',' << (ctx.w8a8_kernel() == W8A8Kernel::AvxVnni);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX info{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&info),
                              sizeof(info))) throw std::runtime_error("process memory query failed");
    std::cout << ',' << info.WorkingSetSize << ',' << info.PrivateUsage << ',' << info.PeakWorkingSetSize;
#else
    std::cout << ",,,";
#endif
    std::cout << '\n';
}

// Read the same logical matrix without any dot products. Bytes include scales.
// Eight accumulators avoid a single serial dependency across the whole scan.
std::uint64_t checksum(const void* data, std::size_t bytes) {
    auto* p = static_cast<const unsigned char*>(data);
    if (bytes % 64) throw std::logic_error("expected whole cache lines");
    std::uint64_t sum[8]{};
    for (std::size_t i = 0; i < bytes; i += 64) {
        std::uint64_t line[8];
        std::memcpy(line,p+i,64);
        for (int j = 0; j < 8; ++j) sum[j] += line[j];
    }
    std::uint64_t total = 0;
    for (auto x : sum) total += x;
    return total;
}

void micro(int k, int n, int loops) {
    Tensor w({k,n}), x({1,k}), y({1,n});
    for (std::size_t i = 0; i < w.numel(); ++i) w.data<float>()[i] = float(int((i*37)%251)-125);
    for (int i = 0; i < k; ++i) x.data<float>()[i] = float(i%17-8);
    PackedMatMulRhs weights[] = {{w,false,layouts[0]}, {w,false,layouts[1]}};
    weights[0].preinterleave_w8a8();
    W8A8Workspace ws(1,k,128);
    ws.quantize(x);
    for (int read = 0; read < (loops == 1 ? 2 : 1); ++read) {
        for (int trial = -1; trial < 11; ++trial) {
            for (int slot = 0; slot < 2; ++slot) {
                const int id = (trial+slot+1)%2;
                const auto& rhs = weights[id];
                const auto start = Clock::now();
                std::uint64_t digest = 0;
                if (read) {
                    const auto scales = std::size_t(k/128)*n*sizeof(float);
                    const void* codes = id ? static_cast<const void*>(rhs.int4_data()) :
                                             static_cast<const void*>(rhs.int8_data());
                    digest = checksum(codes,rhs.size_bytes()-scales) + checksum(rhs.scales(),scales);
                } else {
                    for (int i = 0; i < loops; ++i) ws.project(rhs,y);
                }
                const double elapsed = ms(start)/loops;
                if (!read) digest = checksum(y.data(),y.size_bytes());
                if (trial >= 0)
                    std::cout << (read ? "read" : loops == 1 ? "stream" : "hot") << ',' << trial
                              << ',' << names[id] << ',' << k << ',' << n << ',' << rhs.size_bytes()
                              << ',' << elapsed << ',' << digest << '\n';
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    if (argc == 2 && std::string(argv[1]) == "micro") {
        std::cout << "case,trial,mode,k,n,bytes,ms,digest\n";
        micro(128,64,30000);
        micro(2048,49152,1);
    } else if (argc == 4 && (std::string(argv[3]) == "w8a8" || std::string(argv[3]) == "w4a8")) {
        memory(argv[1],argv[2],std::string(argv[3]) == "w4a8");
    } else if (argc == 5 && std::string(argv[3]) == "compare") {
        compare(argv[1],argv[2],argv[4]);
    } else throw std::invalid_argument("expected micro or model.mpf samples.txt w8a8|w4a8|compare logits.csv");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
