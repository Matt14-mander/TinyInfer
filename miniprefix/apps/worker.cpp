#include "miniprefix/quantized_cpu_runner.h"
#include "protocol/response.h"
#include "protocol/session.h"
#include "worker_config.h"
#include <iostream>

using namespace miniprefix;

namespace {
std::unique_ptr<ModelRunner> make_runner(const worker::WorkerConfig& config) {
    using namespace tinyinfer::cpu;
    const auto& backend = config.backend;
    const int context = config.engine.context;
    if (backend == "cpu") {
        auto pool = config.cpu.make_pool();
        return make_cpu_runner(
            ModelWeights::load(config.model), context, config.kv, std::move(pool));
    }
    if (backend == "cpu-w8a8" || backend == "cpu-w8a8-paged") {
        auto pool = config.cpu.make_pool();
        auto model =
            load_mpfx_decoder(config.model, context, WeightLayout::Int8Panel64, {64, false});
        model.plan.preinterleave_w8a8();
        auto scheduler = std::make_shared<ProjectionScheduler>(pool);
        if (backend == "cpu-w8a8-paged")
            return make_paged_quantized_cpu_runner(std::move(model), scheduler, config.kv);
        DenseKvConfig dense;
        if (config.dense_kv_bytes)
            dense.budget_bytes = *config.dense_kv_bytes;
        return make_quantized_cpu_runner(std::move(model), scheduler, dense);
    }
#ifdef MINIPREFIX_ENABLE_CUDA
    const auto precision = backend == "cuda-fp16"   ? CudaPrecision::FP16
                           : backend == "cuda-bf16" ? CudaPrecision::BF16
                                                    : CudaPrecision::FP32;
    const auto mode = config.cuda_graphs ? CudaDecodeMode::Graph : CudaDecodeMode::Eager;
    return make_cuda_runner(ModelWeights::load(config.model), context, config.kv, precision, mode);
#else
    throw std::invalid_argument("backend unavailable in this build");
#endif
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << worker::usage();
            return 0;
        }
        const std::vector<std::string_view> args(argv + 1, argv + argc);
        const auto config = worker::parse(args, worker::Environment::current());
        Engine engine(make_runner(config), config.engine);
        protocol::ready(std::cout,
                        engine.runner().config().vocabulary,
                        engine.runner().config().eos,
                        config.engine.context,
                        config.backend);
        return protocol::serve(engine, std::cin, std::cout);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
