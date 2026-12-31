# MiniPrefix

MiniPrefix 是建立在 TinyInfer 之上的原生 LLM 生成引擎，面向单机单 GPU 的学习与实验。
已接入 [Qwen2.5-1.5B-Instruct](docs/qwen2.md) 和 SmolLM2-135M-Instruct，并实现分页 KV、
非整页精确前缀复用、事务式写时复制（COW）及可复核的成本测量。

CUDA Worker 支持 `--backend cuda`（FP32）、`cuda-fp16` 和 `cuda-bf16`。
两种混合精度都使用 cuBLAS GemmEx、FP32 累加和 FP16 分页 KV，无需重新导出模型。
见[使用方式、显存开销和数值对照](docs/cuda_precision.md)。

MiniPrefix 也可通过 `--backend cpu-w8a8` 运行 G64 W8A8 推理。
[构建、生成与逐 Token 验收](../docs/benchmarks/quantized-runner/README.md)。
可通过 `--dense-kv-bytes` 限制 [Dense KV 预算](../docs/benchmarks/dense-serving/README.md)。
该后端通过 [DecoderKvStorage](../docs/benchmarks/decoder-kv/README.md) 使用独立 Dense KV。
通过 `--backend cpu-w8a8-paged --block-tokens 16 --kv-blocks 128` 可选择
[W8A8 分页 KV](../docs/benchmarks/paged-decoder/README.md)，默认使用
[分段 Paged Attention](../docs/benchmarks/segmented-attention/README.md) 直接读取各物理页。
增加 `--prefix-cache-blocks 64` 启用 [W8A8 精确前缀共享与写时复制](../docs/benchmarks/quantized-prefix/README.md)。
缓存默认关闭。跨请求复用需要保持同一 Worker 存活，单次生成命令退出后不会保留缓存。

Dense 与分页 W8A8 均支持 [多请求 Decode 批量事务](../docs/benchmarks/decode-batch/README.md)。
参见 [P11.7 批量 Prefill 使用与综合验收](../docs/benchmarks/cpu-prefill-acceptance/README.md)，含多请求示例、默认策略和持续到达对照。
两种后端也支持[变长 Prefill 与混合批次](../docs/benchmarks/cpu-ragged-prefill/README.md)。
只计算各请求本次追加的 Token，可用 `NativeEngine.prefill_batch_stats()` 查看纯 Prefill、混合批次和回退计数。
开启前缀缓存的分页 W8A8 后端会[检查前缀依赖并安全组批](../docs/benchmarks/cpu-prefix-batching/README.md)。
设置 `--decode-target-us 65000` 可试用[动态分块和 Decode 延迟保护](../docs/benchmarks/cpu-dynamic-budget/README.md)，默认关闭。
在正数目标下，追加 `--latency-policy joint` 可启用[等待时间感知调度和 Prefill 最小服务保障](../docs/benchmarks/cpu-joint-latency/README.md)，
选择 `--latency-policy auto` 可按负载切换策略。
默认仍使用固定预算。[P11.8 验收](../docs/benchmarks/cpu-scheduling-acceptance/README.md)汇总四种配置，
[调度器说明](src/scheduler/README.md)列出回退规则和 `NativeEngine.scheduling_stats()` 字段。
前序发布可能改变匹配、需要淘汰或页空间不足时，仍先完成前序请求的本次追加和发布。
批量投影可以缩短整批处理时间，但排在前面的请求可能更晚拿到首个 Token。
详见 [SmolLM2 Prefill 对照与瓶颈分析](../docs/benchmarks/cpu-prefill-profile/README.md)。
批量 Prefill 和混合批次默认在同一个线程池内[跨请求与 GQA 查询头并行](../docs/benchmarks/cpu-prefill-attention/README.md)。
小任务和不支持稳定 KV 视图的存储自动使用串行 Attention。
W8A8 批量 Prefill 还会跨层复用 RoPE 表，合并 FFN 残差与下一层 RMSNorm，
并按输入规模并行执行 SwiGLU 和激活量化。详见[非矩阵算子对照](../docs/benchmarks/cpu-prefill-operators/README.md)。
各投影的行数、线程数、权重复用与计算耗时见 [W8A8 Prefill GEMM 基线](../docs/benchmarks/cpu-prefill-gemm/README.md)。
批量 Prefill 的 Gate/Up 和 Down 支持 [AVX-VNNI 寄存器分块对照](../docs/benchmarks/cpu-prefill-tiles/README.md)，
保留原 4×32 内核。分块选择不改变权重文件格式、KV 布局和 Decode 投影。
多线程 W8A8 批量 Prefill 默认[联合派发 QKV 和 Gate/Up](../docs/benchmarks/cpu-prefill-dispatch/README.md)。
Dense 和 Paged Runner 均可用 `PrefillDispatch::Separate` 复现独立派发，或用 `PrefillDispatch::Balanced` 额外拆分尾块。
Engine 按现有调度顺序自动组批。两行及以上的 W8A8 Decode 使用[按层批量 GEMM](../docs/benchmarks/cpu-batched-decode/README.md)，
RoPE 和 Attention 仍使用每个请求自己的位置与历史。可用 `NativeEngine.decode_batch_stats()` 查看批次统计。
批量投影按工作量调整线程数，保留手动设置。参见[逐层耗时、微内核与批量调度基准](../docs/benchmarks/cpu-decode-profile/README.md)。
W8A8 Decode 可在同一线程池内并行计算多个请求和 GQA 查询头。详见[并行 Attention 与上下文长度基准](../docs/benchmarks/cpu-batch-attention/README.md)。
连续 FP32 激活使用 SwiGLU、RMSNorm 快速路径，Decode 按位置复用 RoPE。参见[算子耗时与长短提示对照](../docs/benchmarks/cpu-decoder-ops/README.md)。
长提示 B=8 的逐步诊断、三种前缀缓存状态下的持续到达测试及复现方法见[CPU Decode 稳定性验收](../docs/benchmarks/cpu-decode-stability/README.md)。
三个 CPU 后端都可用 [Worker 具名参数](apps/README.md) 设置线程数和绑核偏好。
W8A8 Worker 可用 `--cpu-policy adaptive` 启用自适应等待与 Attention 线程调度。
默认 `blocking`。适用范围和两版对照见[CPU 负载感知调度](../docs/benchmarks/cpu-load-aware/README.md)。

## 当前开发阶段

以下状态按 **2026-11-08 的 main 分支**核对。当前处于 **M5 前缀复用优化及执行路径优化**；
完整路线和验收门槛见 [开发路线](docs/roadmap.md)。

| 阶段 | 当前进展 |
| --- | --- |
| M0 架构骨架 | 已完成目录、数据契约与可选 CMake 入口 |
| M1 引擎与参考路径 | 已有请求生命周期、独立 Scheduler、统一 KVManager、容量预约与请求级容量错误隔离；抢占重算待实现 |
| M2 真实模型正确性 | SmolLM2-135M-Instruct FP32 的 CPU/CUDA 输出已通过独立 Transformers 对照 |
| M3 GPU 完整执行 | 已有完整 forward、权重/KV 常驻、增量页表更新与事务式部分页 COW |
| M4 端到端基线 | 已有本地 CLI、事件流、dense/paged 基线及 off/cold/hot 缓存收益实验 |
| M5 前缀复用优化 | 已有精确 trie/LRU、非整页命中、多轮历史快照、成本观测、CUDA 合并复制及发布元数据优化；持续完善中 |

## 已实现能力

- **模型与入口：**原生 CPU/CUDA runner、严格的 FP32 权重加载、本地 worker 协议、
  Python `NativeEngine` IPC 客户端、文本 CLI 和 [OpenAI 兼容 HTTP/SSE 服务](apps/README.md#http-服务)。权重准备及运行见 [真实模型指南](docs/real_model.md)。
- **调度与生命周期：**轮间补位、decode 优先、chunked prefill、token budget、Greedy、温度与 Top-p 采样、
  EOS/长度完成、取消、错误终态与清理。独立 [Scheduler](src/scheduler/README.md) 管理顺序及预算，
  Engine 协调请求与前缀恢复。
- **KV 与容量：**CPU/CUDA 共用 [KVManager](include/miniprefix/kv_manager.h)，管理页池、
  序列页表、引用及追加事务；backend 管理 payload、设备页表与同步。
  [容量准入](docs/capacity_admission.md) 按完整生成的最坏页数预约，不抵扣潜在共享收益。
- **非整页精确复用：**[前缀缓存](docs/partial_prefix_cache.md) 支持完整页和部分尾页快照，
  沿完整因果历史查找最长 token 前缀，并用 LRU 管理缓存引用。缓存默认关闭。
  prefill 完成和每次成功 decode 后发布已提交历史；新采样 token 在实际 forward 前不缓存。
- **共享尾页 COW：**[部分页事务](docs/partial_page_cow.md) 在写入共享尾页前复制有效 KV，
  失败时恢复旧映射并回收新页。CUDA 已将逐层 K/V 复制合并为两次二维复制，见
  [跨层合并复制](docs/merged_cuda_cow.md)。
- **成本与发布优化：**独立 `COST_STATS` / `COST_TIMING` 观测查找、发布及复制成本，
  保持既有 `STATS` 布局；耗时采集默认关闭。已接入
  [发布路径提示和快照元数据复用](docs/prefix_publication.md)，保留逐步发布与历史快照语义。

## 验证与性能证据

| 范围 | 入口与证据 |
| --- | --- |
| 真实模型数值与多轮生命周期 | [当前多轮验收工具](tools/verify_generation_history.py)、[CUDA 合并复制回归报告](docs/acceptance/merged-cow-review.md) |
| 非整页缓存正确性 | [验收报告](docs/acceptance/partial-prefix-cache.md)：独立索引参考、CPU/CUDA COW、容量与资源回收 |
| 缓存收益及成本 | [测量协议](docs/partial_prefix_costs.md)、[成本验收](docs/acceptance/partial-prefix-cost-review.md)：off/cold/hot 对照与单独 profiling |
| CUDA COW 优化 | [同机旧/新对比](docs/acceptance/merged-cow-review.md)：复制阶段显著下降，端到端收益随负载波动 |
| 发布元数据优化 | [实现与测量方法](docs/prefix_publication.md)、[原始对比](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-comparison.json)、[CPU](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-cpu-tests.log) / [CUDA](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-cuda-tests.log) 回归日志 |
| 持续压力与瓶颈 | [原生 Engine 压测](docs/long_running_stress.md)，与 worker IPC 端到端测量分别报告 |
| 持续到达与饱和吞吐 | [CUDA worker 到达速率扫描、尾延迟与调度重叠评估](docs/acceptance/sustained-arrivals.md) |
| GPU greedy 采样 | [逐 kernel 时间线与持续到达同机对照](docs/acceptance/gpu-greedy.md) |
| 残差与 RMSNorm 融合 | [数值回归、启动间隙与持续到达对照](docs/acceptance/residual-rms.md) |

2026-11-04 的 CUDA 合并复制报告记录 CPU 56/56、CUDA 65/65 测试通过，CUDA memcheck
零错误/零泄漏，以及 44 个真实多轮用例和 196,608 个 logits 的独立对照。
这些是对应版本与环境的验收记录；旧 [dense](docs/acceptance/baseline-smollm2-fp32.md)、
[paged](docs/acceptance/paged-kv-smollm2-fp32.md) 和 [整页缓存收益](docs/prefix_benefit.md)
作为历史基线保留。当前非整页路径的性能应使用上述新协议测量。

缓存收益实验报告单请求输出吞吐，热缓存准备成本不计入热请求延迟。
元数据微基准和 CUDA event 复制计时各有独立范围，不能直接换算成端到端加速。

## 当前边界与下一步

- CUDA 和 W8A8 CPU runner 支持跨请求 decode、变长 prefill 和两者混合计算。FP32 CPU runner 保留逐请求参考路径。CUDA 执行边界与同机对照见[验收报告](docs/acceptance/packed-prefill-review.md)。
- 多轮复用由调用方提交完整历史 token 和新的 request ID；尚无自动会话存储或历史拼接。
- 最多复用 `prompt.size() - 1` 个 token，至少留下一个 token 计算 logits；没有 cached-logits 路径。
- CUDA Worker 可通过 `--cuda-graphs` 重放单 token 前向和 2–8 行纯 Decode 批次。详见[CUDA Graph 对照实验](docs/cuda_decode_graphs.md)。
- 抢占重算、CPU/GPU 异步流水与多 GPU 仍待实现。
- [历史调度原型](../legacy/serving_scheduler/README.md) 默认不参与构建。抢占重算仍可在旧原型中复现，详见[迁移边界](docs/migration.md)。

## 目录

```text
miniprefix/
├── CMakeLists.txt                 # 可选 contracts、kv、scheduler、engine、workers 和基准
├── include/miniprefix/            # 请求、模型、Engine、KV、调度与统计 API
├── src/
│   ├── engine/                    # 请求生命周期、迭代协调、事件与采样
│   ├── scheduler/                 # 轮次补位、稳定 decode 优先顺序与输入预算
│   ├── model/                     # 配置与权重加载
│   ├── kv/                        # 页池、精确前缀索引、LRU、容量与 COW 事务
│   ├── prefix/                    # 前缀策略说明；实现位于 kv/
│   └── backend/
│       ├── cpu/                   # 原生 FP32 模型执行与参考路径
│       └── cuda/                  # GPU 模型/KV、设备页表及复制/计算
├── bindings/python/               # NativeEngine 本地 IPC 客户端
├── apps/                          # 原生 worker、协议组件与 Python 文本 CLI
├── configs/                       # 模型/引擎配置约定
├── tests/                         # 单元、差分、生命周期与设备回归
├── benchmarks/                    # 压力、索引/发布微基准和缓存收益实验
├── tools/                         # 模型准备与独立数值验收
└── docs/                          # 架构、契约、路线、测量协议与历史证据
```

## 构建与运行

从仓库根目录构建 CPU worker 和测试：

```bash
cmake -S . -B build-miniprefix -DCMAKE_BUILD_TYPE=Release \
  -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_BUILD_TESTS=ON
cmake --build build-miniprefix
ctest --test-dir build-miniprefix --output-on-failure
```

`TINYINFER_BUILD_MINIPREFIX` 默认 OFF。启用后提供 `MiniPrefix::contracts`、`MiniPrefix::kv`、
`MiniPrefix::scheduler`、`MiniPrefix::engine` 和 `miniprefix_worker`。
在已配置 CUDA 工具链的环境中另加 `-DTINYINFER_ENABLE_CUDA=ON`，可构建 `miniprefix_cuda_worker`。

`TINYINFER_ENABLE_NATIVE_ARCH=ON` 对 TinyInfer 和 MiniPrefix 的 C++ 编译单元启用本机指令集优化。
默认关闭，适合构建需要在不同 CPU 上运行的程序。C++ 编译告警不受该开关影响。
所有原生[基准和分析工具](benchmarks/README.md)都需要额外开启 `TINYINFER_BUILD_BENCHMARKS=ON`。
关闭基准时仍可运行完整 CTest，包括启用 CUDA 时的 Attention 正确性测试。

构建原生 worker 不需要下载模型或安装 Python 推理框架。文本 CLI
`python -m miniprefix.apps.generate` 需要显式提供本地模型目录与 worker，准备命令见
[真实模型指南](docs/real_model.md)。Python 负责 tokenizer、IPC 和展示，模型推理在原生 worker 中执行。
