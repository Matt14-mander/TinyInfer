#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <chrono>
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
