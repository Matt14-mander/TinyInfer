#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;
std::uint64_t peak_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info))) return info.PeakWorkingSetSize;
#elif defined(__linux__) || defined(__APPLE__)
    rusage info{};
    if (!getrusage(RUSAGE_SELF, &info)) {
#ifdef __APPLE__
        return info.ru_maxrss;
#else
        return static_cast<std::uint64_t>(info.ru_maxrss)*1024;
#endif
    }
#endif
    return 0;
}
MpfxDecoder mixed(const char* path, const char* selection) {
    if (!selection) {
        auto model = load_mpfx_decoder(path, 96);
        if (!model.plan.preinterleaved()) throw std::runtime_error("expected MPFQ0002");
        return model;
    }
    const auto plan = read_int4_plan(selection);
    return load_mpfx_decoder(path, 96, WeightLayout::Int4K4, plan.quantization, plan.overrides);
}

void deployment(const char* path, const char* samples, const char* selection) {
    std::ifstream input(samples);
    std::string kind, name;
    std::vector<std::int32_t> prompt(32);
    input >> kind >> name;
    for (auto& token : prompt)
        if (!(input >> token) || kind != "text") throw std::runtime_error("bad prompt");
    const auto start = Clock::now();
    auto model = mixed(path, selection);
    const auto loaded = Clock::now();
    const auto peak = peak_bytes();
    auto ctx = model.plan.create_context();
    auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound,
                                             40, SpinPolicy::Adaptive);
    ctx.set_thread_pool(pool);
    const auto logits = ctx.prefill(prompt);
    const auto* p = logits.data<float>();
    const auto token = std::max_element(p, p + logits.numel()) - p;
    const auto first = Clock::now();
    const auto first_peak = peak_bytes();
    auto ms = [](auto duration) { return std::chrono::duration<double,std::milli>(duration).count(); };
    std::cout << std::setprecision(12) << std::filesystem::file_size(path) << ','
              << model.plan.packed_weight_bytes() << ',' << peak << ',' << first_peak << ','
              << ms(loaded-start) << ',' << ms(first-loaded) << ',' << ms(first-start) << ','
              << token << '\n';
}

struct Faults {
    std::uint64_t total, major, private_bytes;
};

Faults faults() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX info{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&info),
                              sizeof(info))) throw std::runtime_error("memory query failed");
    return {info.PageFaultCount, 0, info.PrivateUsage};
#elif defined(__linux__) || defined(__APPLE__)
    rusage info{};
    if (getrusage(RUSAGE_SELF, &info)) throw std::runtime_error("getrusage failed");
    return {static_cast<std::uint64_t>(info.ru_minflt + info.ru_majflt),
            static_cast<std::uint64_t>(info.ru_majflt), 0};
#else
    throw std::runtime_error("page fault counters unavailable");
#endif
}

WeightLoading policy(std::string_view mode) {
    if (mode == "async") return WeightLoading::AsyncFixed;
    if (mode == "adaptive") return WeightLoading::AsyncAdaptive;
    if (mode == "demand") return WeightLoading::OnDemand;
    if (mode == "prefetch") return WeightLoading::Prefetch;
    if (mode == "eager") return WeightLoading::Eager;
    throw std::invalid_argument("invalid segmented load mode");
}

void startup(const char* path, const char* samples, std::string_view mode, bool hold, bool profile) {
    const bool segmented = mode != "map" && mode != "copy";
    std::ifstream input(samples);
    std::string kind, name;
    input >> kind >> name;
    std::vector<std::int32_t> prompt(32);
    for (auto& id : prompt)
        if (!(input >> id) || kind != "text") throw std::runtime_error("bad prompt");
    const auto before = faults();
    const auto start = Clock::now();
    auto model = segmented ? map_segmented_mpfx(path, 96, policy(mode))
                           : mode == "map" ? map_mpfx_decoder(path, 96) : load_mpfx_decoder(path, 96);
    const auto loaded = Clock::now();
    if (model.plan.memory_mapped() != (mode != "copy")) throw std::runtime_error("wrong load mode");
    const auto at_load = faults();
    const auto load_peak = peak_bytes();
    auto ctx = model.plan.create_context();
    ctx.set_thread_pool(std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound,
                                                      40, SpinPolicy::Adaptive));
    const auto y = ctx.prefill(prompt);
    const auto* p = y.data<float>();
    const auto token = std::max_element(p, p+y.numel()) - p;
    const auto first = Clock::now();
    const auto after = faults();
    auto ms = [](auto d) { return std::chrono::duration<double,std::milli>(d).count(); };
    std::cout << std::setprecision(12) << ms(loaded-start) << ',' << ms(first-loaded) << ','
              << ms(first-start) << ',' << at_load.total-before.total << ','
              << after.total-at_load.total << ',' << after.major-before.major << ','
              << peak_bytes() << ',' << after.private_bytes << ',' << token;
    if (segmented) std::cout << ',' << load_peak << ',' << at_load.major-before.major;
    if (profile) {
        const auto s = model.plan.warmup_stats();
        std::cout << ',' << s.validated << ',' << s.waits << ',' << s.wait_ns << ','
                  << s.window << ',' << s.peak_window;
    }
    std::cout << std::endl;
    if (hold) std::cin.get();
}

void verify_mixed(const char* path, const char* packed, const char* plan, const char* samples,
                  const char* mode = nullptr) {
    auto online = mixed(path, plan);
    auto offline = mode ? map_segmented_mpfx(packed, 96, policy(mode))
                        : plan ? mixed(packed, nullptr) : map_mpfx_decoder(packed, 96);
    if (online.plan.packed_weight_bytes() != offline.plan.packed_weight_bytes())
        throw std::runtime_error("packed sizes differ");
    auto a = online.plan.create_context();
    auto b = offline.plan.create_context();
    auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound,
                                             40, SpinPolicy::Adaptive);
    for (auto* ctx : {&a, &b}) {
        ctx->set_thread_pool(pool);
        ctx->set_decode_teams({6,1,1,6,9,9,9,16});
        ctx->enable_joint_decode(true);
    }
    std::ifstream input(samples);
    std::size_t texts = 0;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        std::string kind, name;
        row >> kind >> name;
        if (kind != "text") continue;
        ++texts;
        std::vector<std::int32_t> ids(96);
        for (auto& id : ids)
            if (!(row >> id)) throw std::runtime_error("short text");
        a.reset();
        b.reset();
        std::vector<std::int32_t> prompt(ids.begin(), ids.begin()+32);
        for (int step = 0; step <= 64; ++step) {
            auto x = step ? a.decode(ids[31+step]) : a.prefill(prompt);
            auto y = step ? b.decode(ids[31+step]) : b.prefill(prompt);
            if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
                throw std::runtime_error("mixed logits mismatch " + name + " step " + std::to_string(step));
        }
        std::cout << name << ",65," << online.config.vocabulary << '\n';
    }
    if (!texts) throw std::runtime_error("no verification samples");
}

// Keep one context per policy alive, but time uninterrupted 256-token
// stretches. Buffer timings until after each stretch to avoid per-token I/O.
void continuous(const char* path, const char* samples) {
    std::ifstream file(samples);
    std::vector<std::int32_t> ids;
    for (std::string line; std::getline(file, line);) {
        std::istringstream row(line);
        std::string kind, name;
        row >> kind >> name;
        if (kind == "text")
            for (int id; row >> id;) ids.push_back(id);
    }
    if (ids.size() < 6*288) throw std::runtime_error("short continuous input");
    const char* modes[] = {"prefetch", "async", "adaptive"};
    auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound,
                                             40, SpinPolicy::Adaptive);
    auto a = map_segmented_mpfx(path, 288, policy(modes[0])).plan.create_context();
    auto b = map_segmented_mpfx(path, 288, policy(modes[1])).plan.create_context();
    auto c = map_segmented_mpfx(path, 288, policy(modes[2])).plan.create_context();
    DecodeContext* contexts[] = {&a, &b, &c};
    for (auto* ctx : contexts) {
        ctx->set_thread_pool(pool);
        ctx->set_decode_teams({6,1,1,6,9,9,9,16});
        ctx->enable_joint_decode(true);
        ctx->prefill({ids[0]});
        ctx->decode(ids[1]);
    }
    int order[] = {0,1,2};
    int trial = 0;
    std::cout << std::setprecision(12);
    do {
        const auto begin = ids.begin() + trial*288;
        const std::vector<std::int32_t> prompt(begin, begin+32);
        std::vector<tinyinfer::Tensor> reference;
        reference.reserve(256);
        for (int slot = 0; slot < 3; ++slot) {
            auto& ctx = *contexts[order[slot]];
            ctx.reset();
            ctx.prefill(prompt);
            double times[256];
            std::vector<tinyinfer::Tensor> outputs;
            outputs.reserve(256);
            for (int i = 0; i < 256; ++i) {
                const auto start = Clock::now();
                outputs.emplace_back(ctx.decode(begin[32+i]));
                times[i] = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            }
            if (slot == 0) reference = std::move(outputs);
            for (int i = 0; i < 256; ++i) {
                if (slot && (outputs[i].shape() != reference[i].shape() ||
                             std::memcmp(outputs[i].data(), reference[i].data(), reference[i].size_bytes())))
                    throw std::runtime_error("continuous decode logits mismatch");
                std::cout << trial << ',' << slot << ',' << modes[order[slot]] << ','
                          << i << ',' << times[i] << '\n';
            }
        }
        ++trial;
    } while (std::next_permutation(order, order+3));
}

void compare(const MpfxDecoder& online, const MpfxDecoder& offline) {
    if (online.plan.packed_weight_bytes() != offline.plan.packed_weight_bytes())
        throw std::runtime_error("packed sizes differ");
    auto a = online.plan.create_context();
    auto b = offline.plan.create_context();
    for (int length : {1, 4, 15, 32, 33}) {
        a.reset();
        b.reset();
        std::vector<std::int32_t> ids;
        for (int i = 0; i < length; ++i)
            ids.push_back((1 + 123*i + 17*i*i) % online.config.vocabulary);
        for (int step = 0; step <= 8; ++step) {
            const auto token = ids[step % length];
            const auto x = step ? a.decode(token) : a.prefill(ids);
            const auto y = step ? b.decode(token) : b.prefill(ids);
            if (x.shape() != y.shape() || std::memcmp(x.data(), y.data(), x.size_bytes()))
                throw std::runtime_error("logits differ for prompt " + std::to_string(length) +
                                         " step " + std::to_string(step));
        }
    }
    std::cout << "45 identical outputs, vocabulary " << online.config.vocabulary << '\n';
}
}

int main(int argc, char** argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "continuous") {
        continuous(argv[2], argv[3]);
        return 0;
    }
    if (argc == 5 && (std::string_view(argv[1]) == "warmup" || std::string_view(argv[1]) == "startup" || std::string_view(argv[1]) == "hold")) {
        startup(argv[2], argv[3], argv[4], std::string_view(argv[1]) == "hold",
                std::string_view(argv[1]) == "warmup");
        return 0;
    }
    if (argc == 6 && std::string_view(argv[1]) == "verify-segments") {
        verify_mixed(argv[2], argv[3], nullptr, argv[4], argv[5]);
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "verify-map") {
        verify_mixed(argv[2], argv[2], nullptr, argv[3]);
        return 0;
    }
    if ((argc == 4 || argc == 5) && std::string_view(argv[1]) == "deploy") {
        deployment(argv[2], argv[3], argc == 5 ? argv[4] : nullptr);
        return 0;
    }
    if (argc == 6 && std::string_view(argv[1]) == "verify-mixed") {
        verify_mixed(argv[2], argv[3], argv[4], argv[5]);
        return 0;
    }
    if (argc < 3 || argc > 4)
        throw std::invalid_argument("usage: tinyinfer_checkpoint_bench online|offline|panel64|k4 file OR check model.mpf model.mpfq");
    const std::string_view mode(argv[1]);
    if (mode == "check" && argc == 4) {
        auto packed = load_mpfx_decoder(argv[3], 41);
        const auto options = packed.plan.int8_options();
        if (!options) throw std::invalid_argument("expected an MPFQ checkpoint");
        auto source = load_mpfx_decoder(argv[2], 41, WeightLayout::Int8Panel64, *options);
        compare(source, packed);
        return 0;
    }
    if (argc == 3 && (mode == "panel64" || mode == "k4")) {
        const auto start = Clock::now();
        auto model = load_mpfx_decoder(argv[2], 72);
        const auto loaded = Clock::now();
        if (mode == "k4") model.plan.preinterleave_w8a8();
        const auto ready = Clock::now();
        const auto peak = peak_bytes();
        auto ctx = model.plan.create_context();
        ctx.enable_w8a8();
        auto y = ctx.prefill(std::vector<std::int32_t>(64, 1));
        for (int i = 0; i < 8; ++i) y = ctx.decode(1);
        std::cout << mode << ',' << model.plan.packed_weight_bytes() << ',' << ctx.w8a8_workspace_bytes()
                  << ',' << peak << ',' << peak_bytes() << ','
                  << std::chrono::duration<double,std::milli>(loaded-start).count() << ','
                  << std::chrono::duration<double,std::milli>(ready-loaded).count() << '\n';
        return 0;
    }
    if (argc != 3 || (mode != "online" && mode != "offline")) throw std::invalid_argument("bad benchmark mode");
    const auto start = Clock::now();
    auto model = mode == "online" ? load_mpfx_decoder(argv[2], 41, WeightLayout::Int8Panel64)
                                  : load_mpfx_decoder(argv[2], 41);
    const auto loaded = Clock::now();
    if (!model.plan.int8_options()) throw std::invalid_argument("expected an INT8 model");
    const auto peak = peak_bytes();
    auto ctx = model.plan.create_context();
    const auto logits = ctx.prefill({1});
    const auto first = Clock::now();
    std::cout << mode << ',' << std::filesystem::file_size(argv[2]) << ','
              << model.plan.packed_weight_bytes() << ',' << peak << ','
              << std::chrono::duration<double,std::milli>(loaded-start).count() << ','
              << std::chrono::duration<double,std::milli>(first-start).count() << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
