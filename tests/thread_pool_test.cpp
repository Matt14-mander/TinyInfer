#include "mpfx_fixture.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"
#include "tinyinfer/backend/cpu/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>

#ifdef __linux__
#include <sched.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using namespace std::chrono_literals;

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

// Both teams must be live at the same time. A submit lock spanning a callback
// will time out here even if it would eventually produce the correct result.
void overlap(ThreadPool& pool) {
    std::atomic<int> arrived{0};
    std::promise<void> all_arrived;
    const auto ready = all_arrived.get_future().share();
    pool.begin_dispatch_profile(2);
    auto run = [&](bool fail) {
        try {
            pool.parallel_for(2, [&](auto begin, auto end) {
                require(end == begin + 1, "independent team did not get two lanes");
                if (++arrived == 4)
                    all_arrived.set_value();
                require(ready.wait_for(5s) == std::future_status::ready, "submissions serialized");
                if (fail && begin == 1)
                    throw std::overflow_error("only the first dispatch");
            });
            require(!fail, "worker exception lost");
        } catch (const std::overflow_error&) {
            require(fail, "exception crossed dispatches");
        }
    };
    auto other = std::async(std::launch::async, run, true);
    run(false);
    other.get();
    std::vector<ThreadPool::DispatchSample> trace;
    const auto profile = pool.end_dispatch_profile(&trace);
    require(trace.size() == 2 && profile.submissions == 2 && profile.worker_tasks == 2,
            "concurrent profile lost dispatches");
}

void full_width(ThreadPool& pool) {
    std::promise<void> started, released;
    auto result = released.get_future();
    auto first = std::async(std::launch::async, [&] {
        pool.parallel_for(pool.size(), [&](auto begin, auto) {
            if (begin == 0) {
                started.set_value();
                require(result.wait_for(5s) == std::future_status::ready,
                        "completed lanes not released until whole team joined");
            }
        });
    });
    require(started.get_future().wait_for(5s) == std::future_status::ready, "first team missing");
    std::atomic<std::size_t> count{0};
    pool.parallel_for(73, [&](auto a, auto b) { count += b - a; });
    released.set_value();
    first.get();
    require(count == 73, "partial capacity dropped work");
}

void stress(ThreadPool& pool) {
    std::atomic<unsigned> running{0}, peak{0};
    std::vector<std::future<void>> submitters;
    for (int client = 0; client < 8; ++client) {
        submitters.emplace_back(std::async(std::launch::async, [&, client] {
            for (int i = 0; i < 100; ++i) {
                const auto n = std::size_t(1 + (client * 13 + i) % 53);
                std::atomic<int> hits[53]{};
                pool.parallel_for(
                    n,
                    [&](auto first, auto last) {
                        const auto now = ++running;
                        auto old = peak.load();
                        while (old < now && !peak.compare_exchange_weak(old, now)) {
                        }
                        pool.parallel_for(last - first, [&](auto a, auto b) {
                            require(a == 0 && b == last - first,
                                    "nested submission was not inline");
                            for (auto k = first; k < last; ++k)
                                ++hits[k];
                        });
                        if (i % 7 == 0)
                            std::this_thread::yield();
                        --running;
                    },
                    std::size_t(i % 6));
                for (std::size_t k = 0; k < n; ++k)
                    require(hits[k] == 1, "duplicate or missing work");
            }
        }));
    }
    for (auto& job : submitters)
        job.get();
    require(peak <= pool.size() && running == 0, "oversubscribed pool");
}

#ifdef __linux__
std::set<unsigned> current() {
    std::vector<cpu_set_t> mask(1);
    while (sched_getaffinity(0, mask.size() * sizeof(cpu_set_t), mask.data())) {
        require(errno == EINVAL, "get affinity");
        mask.resize(2 * mask.size());
    }
    std::set<unsigned> ids;
    const auto bytes = mask.size() * sizeof(cpu_set_t);
    for (unsigned cpu = 0; cpu < bytes * 8; ++cpu)
        if (CPU_ISSET_S(cpu, bytes, mask.data()))
            ids.insert(cpu);
    return ids;
}
#endif

void placement() {
    using A = CoreAffinity;
    const auto cpus = core_cpus(A::PerformanceFirst);
    require(core_cpus(A::Unbound).empty(), "default requested placement");
#if defined(__linux__) || defined(__APPLE__)
    require(!cpus.empty(), "no CPU placement slots");
#endif
    require(std::set<unsigned>(cpus.begin(), cpus.end()).size() == cpus.size(), "duplicate core");
    if (cpus.empty())
        return;
    const auto size = std::min<std::size_t>(4, cpus.size());
#ifdef __linux__
    const auto before = current();
    for (auto id : cpus)
        require(before.count(id), "CPU outside allowed mask");
#elif defined(__APPLE__)
    qos_class_t before = QOS_CLASS_UNSPECIFIED;
    int priority = 0;
    require(!pthread_get_qos_class_np(pthread_self(), &before, &priority), "get caller QoS");
#endif
    ThreadPool pool(size, ThreadPolicy::Hybrid, A::PerformanceFirst, 8, SpinPolicy::LoadAware);
    {
        ThreadPool::CallerBinding scope(&pool);
        pool.parallel_for(size, [&](std::size_t id, std::size_t end) {
            require(id + 1 == end, "missing participant in pinned team");
#ifdef __linux__
            const auto mask = current();
            require(mask.size() == 1 && mask.count(cpus[id]), "wrong affinity");
#elif defined(__APPLE__)
            qos_class_t qos;
            require(!pthread_get_qos_class_np(pthread_self(), &qos, nullptr), "get worker QoS");
            if (id)
                require(qos == QOS_CLASS_USER_INITIATED || qos == QOS_CLASS_UTILITY,
                        "worker missing QoS preference");
#endif
        });
    }
    bool failed = false;
    try {
        ThreadPool::CallerBinding scope(&pool);
        pool.parallel_for(size, [](auto id, auto) {
            if (id == 0)
                throw std::overflow_error("test unwind");
        });
    } catch (const std::overflow_error&) {
        failed = true;
    }
    require(failed, "caller exception lost");
    if (size == 4)
        overlap(pool);
#ifdef __linux__
    const auto after = current();
    require(before == after, "caller mask not restored");
    std::async(std::launch::async, [&] {
        ThreadPool::CallerBinding scope(&pool);
        require(core_cpus(A::PerformanceFirst) == std::vector<unsigned>{cpus.front()},
                "discovery ignored a restricted caller mask");
    }).get();
#elif defined(__APPLE__)
    qos_class_t after = QOS_CLASS_UNSPECIFIED;
    int restored = 0;
    require(!pthread_get_qos_class_np(pthread_self(), &after, &restored) && after == before &&
                restored == priority,
            "caller QoS not restored");
    std::async(std::launch::async, [] {
        require(!pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0), "set initial QoS");
        auto requested_qos = [] {
            qos_class_t qos = QOS_CLASS_UNSPECIFIED;
            require(!pthread_get_qos_class_np(pthread_self(), &qos, nullptr), "get requested QoS");
            return qos;
        };
        for (auto affinity : {A::Performance, A::Efficiency}) {
            ThreadPool single(1, ThreadPolicy::Fixed, affinity);
            single.parallel_for(1, [&](auto, auto) {
                const auto expected =
                    affinity == A::Performance ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY;
                require(requested_qos() == expected, "wrong caller QoS");
            });
            require(requested_qos() == QOS_CLASS_DEFAULT, "caller QoS leaked");
        }
    }).get();
#endif
    std::cout << "placement slots " << cpus.size() << '\n';
}

void shared_decode() {
    constexpr auto file = "thread_pool_fixture.mpf";
    mpfx_test::fixture(file, true, 1.f, true, true, 256, 32);
    auto model = load_mpfx_decoder(file, 32, WeightLayout::Int8Panel64, {64, false});
    std::remove(file);
    model.plan.preinterleave_w8a8();
    auto pool = std::make_shared<ThreadPool>(4);
    auto decode = [&](int id) {
        auto context = model.plan.create_context();
        context.set_thread_pool(pool);
        context.enable_joint_decode();
        context.enable_parallel_attention();
        std::vector<Tensor> rows;
        rows.push_back(context.prefill({id, 21, 42, 15, 91, 7, 3}));
        for (int i = 0; i < 12; ++i)
            rows.push_back(context.decode(id + i));
        return rows;
    };
    std::vector<std::vector<Tensor>> expected;
    for (int id = 0; id < 4; ++id)
        expected.push_back(decode(id));
    std::vector<std::future<std::vector<Tensor>>> futures;
    for (int id = 0; id < 4; ++id)
        futures.emplace_back(std::async(std::launch::async, decode, id));
    for (int id = 0; id < 4; ++id) {
        const auto actual = futures[id].get();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto& ref = expected[id][i];
            require(actual[i].numel() == ref.numel() &&
                        !std::memcmp(actual[i].data<float>(), ref.data<float>(), ref.size_bytes()),
                    "shared decode mismatch");
        }
    }
}
} // namespace

int main() try {
    for (auto spin : {0u, 15u}) {
        ThreadPool pool(4, ThreadPolicy::Fixed, CoreAffinity::Unbound, spin, SpinPolicy::LoadAware);
        overlap(pool);
        full_width(pool);
        stress(pool);
    }
    ThreadPool single(1);
    stress(single);
    placement();
    shared_decode();
    std::cout << "concurrent thread pool and decode tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
