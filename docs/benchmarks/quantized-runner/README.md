# P11.2 · MiniPrefix W8A8 Runner

[Windows 记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/quantized-runner/windows.csv) · [Ubuntu 22.04 WSL2 记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/quantized-runner/linux.csv) · [CPU 模型准备](../../cpu-quantized-inference.md)

## 启用

从仓库根目录运行，使用已准备好本地模型和 tokenizer 的 Python 环境。
Windows 可在程序名后加 .exe。ModelRunner 增加了虚函数，已有构建应全量重编。

```sh
cmake -S . -B build-runner -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_BUILD_BENCHMARKS=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON
cmake --build build-runner --target miniprefix_worker miniprefix_quantized_compare miniprefix_quantized_tests miniprefix_engine_prefill_tests
ctest --test-dir build-runner -R "miniprefix_quantized_tests|engine_prefill" --output-on-failure
python -B -m miniprefix.apps.generate --worker build-runner/miniprefix/miniprefix_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --backend cpu-w8a8 --context 96 --chunk-size 7 --prompt "What is the capital of France? Reply with just the city name." --max-new-tokens 16 --json
```

Windows 上此例输入 45 个 Token，输出 The capital of France is Paris.，第 8 个输出为 EOS。
结束时 live_sequences 和 live_kv_bytes 均为 0，峰值 KV 为 4,423,680 字节。

## 模型准备与执行边界

Worker 的 cpu-w8a8 从 MPFX0001 在线打包 G64，使用 4 线程 Fixed 池及默认 Measured 调度器。
cpu、cuda 后端选择和协议 v3 保留。原生调用可自选线程池和调度器策略。

```cpp
#include "miniprefix/quantized_cpu_runner.h"
#include "miniprefix/engine.h"

using namespace tinyinfer::cpu;
using namespace miniprefix;
auto model = load_mpfx_decoder("model.mpf", 256, WeightLayout::Int8Panel64, {64,false});
model.plan.preinterleave_w8a8();
auto pool = std::make_shared<ThreadPool>(4);
auto scheduler = std::make_shared<ProjectionScheduler>(pool);
auto runner = make_quantized_cpu_runner(std::move(model), scheduler);
Engine engine(std::move(runner), {2,32,16,256});
```

- Runner 共享只读 DecoderPlan 权重和同一池的调度校准结果。每个请求独占 DecodeContext、
  工作区和连续 FP32 KV。创建上下文不会重新校准。由 Engine 串行调用，线程池并行化投影。
- Engine 的单请求和批量回退通过 append_scheduled 传递 SchedulePhase，包括仅一个 Token 的
  Prefill 尾块。默认实现转发至已有 append_generation，保留 CUDA 返回 Token ID 的路径。
  直接诊断 append 沿用 Decoder 自动模式。Runner 在追加前分配输出，避免提交 KV 后分配失败。
- 每条活跃请求分配完整上下文的 KV。live_kv_bytes 和 kv_reserved_bytes 计入整段分配，
  peak_kv_bytes 和 forward_tokens 保留累计值。96 Token 的 SmolLM2 每请求约 4.22 MiB，
  未含 scratch、权重和输出。P11.2 仅限制并发数，[P11.3](../dense-serving/README.md) 增加可选 KV 预算。
- 不支持分页、前缀复用、fork 或量化跨请求批量内核。请保留默认分页参数，不能开启前缀缓存。
  当前直接验证的精度是 W8A8。尚未验证其他预交错布局或 CUDA 设备。

## 逐位置验收

```sh
build-runner/miniprefix/miniprefix_quantized_compare build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt
python -B -m unittest discover -s miniprefix/tests -p "test_*.py"
```

SmolLM2-135M-Instruct 与 [P10.7.4](../cpu-acceptance/README.md) 使用相同源。
取英文、中文、Python 各 96 个 Token。参考上下文使用同一份 W8A8 权重，
单线程、无联合投影，首 Token prefill 后逐个 decode。Runner 交替执行两个请求。

1. 第一条逐个追加，前 48 个显式 Prefill，后 48 个 Decode。
2. 第二条按 14、33、1 三块 Prefill，跨过 32 行工作区边界，随后逐个 Decode。
   chunk_checked 标出该请求实际比对的末位，分块内部行没有单独返回 logits。

每个位置对照全部 49,152 维 FP32 logits 的原始字节，任一不一致程序返回非零。
每平台第一条路径 288/288，第二条 153/153。两个平台独立与各自的 Decoder 比较，
不对跨平台或不同精度作逐位相等承诺。CSV 保存校验结果，不保存原始浮点数。
本测试不衡量量化精度误差或服务吞吐。
