#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"
#include "protocol/response.h"
#include "protocol/session.h"
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <string_view>
using namespace miniprefix;
int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 15)
            throw std::invalid_argument(
                "usage: miniprefix_worker MODEL "
                "cpu|cpu-w8a8|cpu-w8a8-paged|cuda|cuda-fp16|cuda-bf16 CONTEXT [BATCH "
                "TOKENS CHUNK BLOCK_TOKENS KV_BLOCKS PREFIX_BLOCKS MAX_WAITING EVENT_SLOTS "
                "HISTORY_CAPACITY HISTORY_TTL_MS DENSE_KV_BYTES]");
        const int context = std::stoi(argv[3]);
        std::unique_ptr<ModelRunner> runner;
        KvCacheConfig kv;
        if (argc > 7)
            kv.block_tokens = std::stoi(argv[7]);
        if (argc > 8)
            kv.max_blocks = std::stoi(argv[8]);
        if (argc > 9)
            kv.prefix_cache_blocks = std::stoi(argv[9]);
        const std::string backend = argv[2];
        DenseKvConfig dense;
        if (argc == 15) {
            std::string_view value(argv[14]);
            const auto end = value.data() + value.size();
            auto parsed = std::from_chars(value.data(), end, dense.budget_bytes);
            if (backend != "cpu-w8a8" || parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument("dense KV budget requires cpu-w8a8 and unsigned bytes");
        }
        if (backend == "cpu-w8a8" || backend == "cpu-w8a8-paged") {
            if (backend == "cpu-w8a8" &&
                (kv.prefix_cache_blocks || kv.block_tokens != KvCacheConfig{}.block_tokens ||
                 kv.max_blocks != KvCacheConfig{}.max_blocks))
                throw std::invalid_argument("cpu-w8a8 uses dense KV; paged options unsupported");
            using namespace tinyinfer::cpu;
            auto model =
                load_mpfx_decoder(argv[1], context, WeightLayout::Int8Panel64, {64, false});
            model.plan.preinterleave_w8a8();
            const auto* setting = std::getenv("MINIPREFIX_CPU_POLICY");
            const std::string_view policy = setting ? setting : "blocking";
            if (policy != "blocking" && policy != "adaptive")
                throw std::invalid_argument("MINIPREFIX_CPU_POLICY requires blocking or adaptive");
            auto pool =
                policy == "adaptive"
                    ? std::make_shared<ThreadPool>(
                          4, ThreadPolicy::Fixed, CoreAffinity::Unbound, 8, SpinPolicy::LoadAware)
                    : std::make_shared<ThreadPool>(4);
            auto scheduler = std::make_shared<ProjectionScheduler>(pool);
            if (backend == "cpu-w8a8-paged")
                runner = make_paged_quantized_cpu_runner(std::move(model), scheduler, kv);
            else
                runner = make_quantized_cpu_runner(std::move(model), scheduler, dense);
        } else if (backend == "cpu")
            runner = make_cpu_runner(ModelWeights::load(argv[1]), context, kv);
#ifdef MINIPREFIX_ENABLE_CUDA
        else if (backend == "cuda" || backend == "cuda-fp16" || backend == "cuda-bf16") {
            const auto precision = backend == "cuda-fp16"   ? CudaPrecision::FP16
                                   : backend == "cuda-bf16" ? CudaPrecision::BF16
                                                            : CudaPrecision::FP32;
            runner = make_cuda_runner(ModelWeights::load(argv[1]), context, kv, precision);
        }
#endif
        else
            throw std::invalid_argument("backend unavailable in this build");
        EngineConfig config;
        config.context = context;
        if (argc > 4)
            config.max_batch_size = std::stoi(argv[4]);
        if (argc > 5)
            config.token_budget = std::stoi(argv[5]);
        if (argc > 6)
            config.prefill_chunk = std::stoi(argv[6]);
        auto bound = [&](int index) {
            int n = std::stoi(argv[index]);
            if (n < 0)
                throw std::invalid_argument("negative lifecycle limit");
            return n;
        };
        if (argc > 10)
            config.max_waiting_requests = bound(10);
        if (argc > 11)
            config.max_event_slots = bound(11);
        if (argc > 12)
            config.history_capacity = bound(12);
        if (argc > 13)
            config.history_ttl_ms = bound(13);
        if (const auto* target = std::getenv("MINIPREFIX_DECODE_TARGET_US")) {
            const auto end = target + std::string_view(target).size();
            const auto parsed = std::from_chars(target, end, config.decode_target_us);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument(
                    "MINIPREFIX_DECODE_TARGET_US requires unsigned microseconds");
        }
        if (const auto* mode = std::getenv("MINIPREFIX_JOINT_LATENCY")) {
            if (std::string_view(mode) == "1")
                config.joint_latency = true;
            else if (std::string_view(mode) != "0")
                throw std::invalid_argument("MINIPREFIX_JOINT_LATENCY requires 0 or 1");
        }
        if (const auto* mode = std::getenv("MINIPREFIX_AUTO_LATENCY")) {
            if (std::string_view(mode) == "1")
                config.auto_latency = true;
            else if (std::string_view(mode) != "0")
                throw std::invalid_argument("MINIPREFIX_AUTO_LATENCY requires 0 or 1");
        }
        Engine engine(std::move(runner), config);
        protocol::ready(std::cout,
                        engine.runner().config().vocabulary,
                        engine.runner().config().eos,
                        context,
                        backend);
        return protocol::serve(engine, std::cin, std::cout);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
