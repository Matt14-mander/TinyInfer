#include "worker_config.h"

#include <cassert>
#include <limits>
#include <stdexcept>

namespace {
using namespace miniprefix::worker;
using tinyinfer::cpu::CoreAffinity;

void rejects(const std::vector<std::string_view>& args, const Environment& env = {}) {
    try {
        parse(args, env);
    } catch (const std::invalid_argument&) {
        return;
    }
    assert(false && "invalid worker configuration accepted");
}

void named_and_legacy() {
    const auto cpu = parse({"--model", "a path/model.mpf"}, {});
    assert(cpu.model == "a path/model.mpf" && cpu.backend == "cpu");
    assert(cpu.engine.context == 512 && cpu.cpu.threads == 1);
    assert(cpu.cpu.affinity == CoreAffinity::Unbound && !cpu.cpu.adaptive);
    assert(!cpu.cuda_graphs && !cpu.dense_kv_bytes);
    for (const auto backend : {"cpu-w8a8", "cpu-w8a8-paged"})
        assert(parse({"m", backend, "512"}, {}).cpu.threads == 4);

    const auto named = parse({"--context=256",
                              "--backend",
                              "cpu-w8a8-paged",
                              "--model",
                              "m",
                              "--batch-size",
                              "8",
                              "--token-budget",
                              "64",
                              "--chunk-size",
                              "24",
                              "--block-tokens",
                              "8",
                              "--kv-blocks",
                              "240",
                              "--prefix-cache-blocks",
                              "10",
                              "--max-waiting-requests",
                              "5",
                              "--max-event-slots",
                              "36",
                              "--history-capacity",
                              "0",
                              "--history-ttl-ms",
                              "50"},
                             {});
    const auto legacy = parse(
        {"m", "cpu-w8a8-paged", "256", "8", "64", "24", "8", "240", "10", "5", "36", "0", "50"},
        {});
    for (const auto* config : {&named, &legacy}) {
        const auto& e = config->engine;
        assert(e.context == 256 && e.max_batch_size == 8 && e.token_budget == 64 &&
               e.prefill_chunk == 24);
        assert(e.max_waiting_requests == 5 && e.max_event_slots == 36 && e.history_capacity == 0 &&
               e.history_ttl_ms == 50);
        assert(config->kv.block_tokens == 8 && config->kv.max_blocks == 240 &&
               config->kv.prefix_cache_blocks == 10);
    }
    const auto bytes = std::to_string(std::numeric_limits<std::size_t>::max());
    assert(
        parse({"m", "cpu-w8a8", "64", "2", "32", "16", "16", "128", "0", "5", "8", "0", "0", bytes},
              {})
            .dense_kv_bytes == std::numeric_limits<std::size_t>::max());
    assert(parse({"--model=m", "--backend=cpu-w8a8", "--dense-kv-bytes=0"}, {}).dense_kv_bytes ==
           0);
    assert(parse({"m", "cuda-fp16", "512", "--cuda-graphs"}, {}).cuda_graphs);
    assert(parse({"--cuda-graphs", "--model=m", "--backend=cuda-bf16"}, {}).cuda_graphs);
}

void policies() {
    const Environment env{"adaptive", "40000", "0", "1"};
    auto defaults = parse({"m", "cpu-w8a8", "256"}, env);
    assert(defaults.cpu.adaptive && defaults.engine.auto_latency &&
           defaults.engine.decode_target_us == 40000);
    const auto manual = parse({"--model=m",
                               "--threads",
                               "2",
                               "--cpu-policy=adaptive",
                               "--latency-policy",
                               "joint",
                               "--decode-target-us=12000"},
                              env);
    auto pool = manual.cpu.make_pool();
    assert(pool->size() == 2 && pool->load_aware());
    assert(manual.engine.joint_latency && !manual.engine.auto_latency &&
           manual.engine.decode_target_us == 12000);
    const auto dynamic = parse({"m", "cpu", "64", "--decode-target-us=10"}, env);
    assert(!dynamic.engine.joint_latency && !dynamic.engine.auto_latency &&
           dynamic.engine.decode_target_us == 10);
    const auto fixed =
        parse({"m", "cpu-w8a8", "64", "--cpu-policy=blocking", "--latency-policy=fixed"},
              {"bad", "bad", "bad", "bad"});
    assert(!fixed.cpu.adaptive && !fixed.engine.auto_latency && !fixed.engine.joint_latency &&
           !fixed.engine.decode_target_us);
    assert(parse({"--model=m", "--affinity=performance"}, {}).cpu.affinity ==
           CoreAffinity::Performance);
    assert(parse({"--model=m", "--affinity=efficiency"}, {}).cpu.affinity ==
           CoreAffinity::Efficiency);
    assert(parse({"--model=m", "--affinity=performance-first"}, {}).cpu.affinity ==
           CoreAffinity::PerformanceFirst);
}

void invalid_options() {
    rejects({});
    rejects({"m", "cpu"});
    rejects({"m", "cpu", "512", "--context=32"});
    rejects({"--model=m", "--unknown=1"});
    rejects({"--model=m", "--threads", "--affinity=unbound"});
    rejects({"--model=m", "--backend=other"});
    rejects({"--model=m", "--affinity=other"});
    rejects({"--model=m", "--cpu-policy=other"});
    for (const auto bad : {"", "0", "-1", "1x", "1025", "2147483648"})
        rejects({"--model=m", "--threads", bad});
    rejects({"--model=m", "--kv-blocks=1", "--prefix-cache-blocks=2"});
    rejects({"--model=m", "--dense-kv-bytes=1"});
    rejects({"--model=m", "--backend=cpu-w8a8", "--kv-blocks=1"});
    rejects({"--model=m", "--cuda-graphs"});
    for (const auto option :
         {"--threads=2", "--affinity=unbound", "--cpu-policy=adaptive", "--cuda-graphs=1"})
        rejects({"m", "cuda", "128", option});
    rejects({"--model=m", "--latency-policy=fixed", "--decode-target-us=1"});
    rejects({"--model=m", "--latency-policy=auto"});
    rejects({"--model=m", "--decode-target-us=4294967296"});
    rejects({"--model=m"}, {"blocking", "1234", "1", "1"});
    rejects({"--model=m"}, {"blocking", "1234", "bad", "0"});
}
} // namespace

int main() {
    named_and_legacy();
    policies();
    invalid_options();
}
