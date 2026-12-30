#include "tinyinfer/backend/cpu/mpfx_decoder.h"
#include "tinyinfer/backend/cpu/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Clock = std::chrono::steady_clock;
using Rows = std::vector<Tensor>;

struct Client {
    std::vector<double> latency;
    Rows logits;
    std::exception_ptr error;
    Clock::time_point end;
};

// Each client owns its KV and scratch. All clients read one prepacked plan.
void prepare(DecodeContext& context, const std::shared_ptr<ThreadPool>& pool, int id) {
    context.set_thread_pool(pool);
    context.enable_joint_decode();
    context.enable_parallel_attention();
    std::vector<std::int32_t> prompt(32);
    for (int i = 0; i < 32; ++i)
        prompt[i] = 10 + 32 * id + i;
    context.prefill(prompt);
}

int token(int id, int step) {
    return 200 + 17 * id + step;
}

void trial(const DecoderPlan& plan,
           const std::shared_ptr<ThreadPool>& pool,
           const std::vector<Rows>& expected,
           int clients,
           int steps,
           int round) {
    std::vector<Client> results(clients);
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable cv;
    int ready = 0;
    bool go = false;
    auto submit = [&](int id) {
        auto& result = results[id];
        bool entered = false;
        try {
            auto context = plan.create_context();
            prepare(context, pool, id);
            result.latency.reserve(steps);
            result.logits.reserve(steps);
            {
                std::unique_lock<std::mutex> lock(mutex);
                entered = true;
                ++ready;
                cv.notify_all();
                cv.wait(lock, [&] { return go; });
            }
            for (int step = 0; step < steps; ++step) {
                const auto begin = Clock::now();
                result.logits.push_back(context.decode(token(id, step)));
                result.end = Clock::now();
                result.latency.push_back(
                    std::chrono::duration<double, std::milli>(result.end - begin).count());
            }
        } catch (...) {
            result.error = std::current_exception();
            if (!entered) {
                std::lock_guard<std::mutex> lock(mutex);
                ++ready;
                cv.notify_all();
            }
        }
    };
    try {
        for (int i = 0; i < clients; ++i)
            threads.emplace_back(submit, i);
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            go = true;
        }
        cv.notify_all();
        for (auto& thread : threads)
            thread.join();
        throw;
    }
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return ready == clients; });
    const auto start = Clock::now();
    go = true;
    lock.unlock();
    cv.notify_all();
    for (auto& thread : threads)
        thread.join();
    auto last = start;
    std::vector<double> ms;
    for (int i = 0; i < clients; ++i) {
        const auto& result = results[i];
        if (result.error)
            std::rethrow_exception(result.error);
        last = std::max(last, result.end);
        ms.insert(ms.end(), result.latency.begin(), result.latency.end());
        for (int step = 0; step < steps; ++step) {
            const auto& row = result.logits.at(step);
            const auto& ref = expected.at(i).at(step);
            if (row.numel() != ref.numel() ||
                std::memcmp(row.data<float>(), ref.data<float>(), ref.size_bytes()))
                throw std::runtime_error("concurrent logits differ from sequential execution");
        }
    }
    std::sort(ms.begin(), ms.end());
    if (round >= 0)
        std::cout << round << ',' << pool->size() << ',' << clients << ',' << steps << ','
                  << ms.size() / std::chrono::duration<double>(last - start).count() << ','
                  << ms[(ms.size() - 1) / 2] << ',' << ms[(95 * ms.size() - 1) / 100] << std::endl;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 6)
        throw std::invalid_argument(
            "usage: shared_decode MODEL [threads=4 rounds=6 steps=16 spin_us=0]");
    const int threads = argc > 2 ? std::stoi(argv[2]) : 4;
    const int rounds = argc > 3 ? std::stoi(argv[3]) : 6;
    const int steps = argc > 4 ? std::stoi(argv[4]) : 16;
    const int spin = argc > 5 ? std::stoi(argv[5]) : 0;
    if (threads < 1 || rounds < 1 || steps < 1 || steps > 1024 || spin < 0)
        throw std::invalid_argument("invalid benchmark settings");
    auto model = load_mpfx_decoder(argv[1], 32 + steps, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    auto pool =
        std::make_shared<ThreadPool>(threads, ThreadPolicy::Fixed, CoreAffinity::Unbound, spin);
    std::vector<Rows> expected(4);
    for (int id = 0; id < 4; ++id) {
        auto context = model.plan.create_context();
        prepare(context, pool, id);
        for (int step = 0; step < steps; ++step)
            expected[id].push_back(context.decode(token(id, step)));
    }
    std::cout << "round,threads,clients,steps,tokens_s,p50_ms,p95_ms\n";
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 3; ++i)
            trial(model.plan, pool, expected, 1 << ((round + 3 + i) % 3), steps, round);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
