#pragma once

#include "miniprefix/engine.h"
#include "tinyinfer/backend/cpu/thread_pool.h"
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace miniprefix::worker {

struct CpuOptions {
    int threads = 1;
    tinyinfer::cpu::CoreAffinity affinity = tinyinfer::cpu::CoreAffinity::Unbound;
    bool adaptive = false;
    std::shared_ptr<tinyinfer::cpu::ThreadPool> make_pool() const;
};

struct WorkerConfig {
    std::string model;
    std::string backend = "cpu";
    EngineConfig engine;
    KvCacheConfig kv;
    std::optional<std::size_t> dense_kv_bytes;
    CpuOptions cpu;
    bool cuda_graphs = false;
};

// Read legacy settings separately so parsing is deterministic and testable.
struct Environment {
    std::optional<std::string> cpu_policy, decode_target_us, joint_latency, auto_latency;
    static Environment current();
};

WorkerConfig parse(const std::vector<std::string_view>& args, const Environment& env);
const char* usage();

} // namespace miniprefix::worker
