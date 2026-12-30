#include "../tests/attention_cases.cuh"
#include <iomanip>
#include <iostream>
#include <string>

namespace {
using miniprefix::attention_test::check;
struct Events {
    cudaEvent_t a = nullptr, b = nullptr;
    Events() {
        check(cudaEventCreate(&a));
        try {
            check(cudaEventCreate(&b));
        } catch (...) {
            cudaEventDestroy(a);
            throw;
        }
    }
    ~Events() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
};

template <class Launch>
void benchmark(const miniprefix::attention_test::Result& result,
               const Launch& launch,
               bool timing) {
    const auto& [dim, length, requests, chunk, rows, kvheads, page, difference, oracle_error] =
        result;
    std::vector<double> before, after;
    if (timing) {
        Events events;
        for (int i = 0; i < 3; ++i) {
            launch(false);
            launch(true);
        }
        check(cudaDeviceSynchronize());
        for (int repeat = 0; repeat < 3; ++repeat)
            for (int order = 0; order < 2; ++order) {
                const bool improved = (repeat + order) % 2;
                check(cudaEventRecord(events.a));
                for (int i = 0; i < 20; ++i)
                    launch(improved);
                check(cudaEventRecord(events.b));
                check(cudaEventSynchronize(events.b));
                check(cudaGetLastError());
                float ms = 0;
                check(cudaEventElapsedTime(&ms, events.a, events.b));
                (improved ? after : before).push_back(ms * 1000 / 20);
            }
    }
    std::cout << std::setprecision(9) << "{\"passed\":true,\"dim\":" << dim
              << ",\"length\":" << length << ",\"requests\":" << requests << ",\"chunk\":" << chunk
              << ",\"rows\":" << rows << ",\"kv_heads\":" << kvheads << ",\"page\":" << page
              << ",\"max_difference\":" << difference << ",\"oracle_error\":" << oracle_error
              << ",\"before_us\":[";
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (i)
            std::cout << ',';
        std::cout << before[i];
    }
    std::cout << "],\"after_us\":[";
    for (std::size_t i = 0; i < after.size(); ++i) {
        if (i)
            std::cout << ',';
        std::cout << after[i];
    }
    std::cout << "]}\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        bool timing = true, required = false, quick = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--check")
                timing = false;
            else if (arg == "--require-device")
                required = true;
            else if (arg == "--quick")
                quick = true;
            else
                throw std::invalid_argument("unknown option");
        }
        return miniprefix::attention_test::run_cases(
            required, quick, [timing](const auto& result, const auto& launch) {
                benchmark(result, launch, timing);
            });
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
