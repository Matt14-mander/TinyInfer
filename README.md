# TinyInfer

TinyInfer 是一个用 C++17 实现的单机 **LLM 推理与 Serving 引擎**。**MiniPrefix** 负责多请求调度、分页 KV 管理与前缀复用，CPU 和 CUDA 后端执行模型计算。已接入 [Qwen2.5-1.5B-Instruct](miniprefix/docs/qwen2.md) 和 [SmolLM2-135M-Instruct](miniprefix/docs/real_model.md)，支持本地 CLI 和 OpenAI 兼容的 HTTP/SSE 对话。

源码版本 [v0.5.0](CMakeLists.txt) · [系统架构](#系统架构) · [核心特性](#核心特性) · [关键量化指标](#关键量化指标) · [快速开始](#快速开始) · [源码与文档](#源码与文档)

## 系统架构

```mermaid
flowchart TB
    http["OpenAI 客户端"] <-->|HTTP / SSE| api["aiohttp · Chat Completions"]
    api <--> client["Python NativeEngine"]
    cli["文本 CLI"] <--> client
    client <-->|本地 IPC| worker["C++ Worker"]
    worker <-->|请求与 token 事件| engine["MiniPrefix Engine<br/>等待队列 · 活跃请求 · 生命周期"]
    engine <-->|负载与调度计划| scheduler["Scheduler<br/>准入 · Decode 优先 · 分块预算"]
    engine <-->|输入行与生成结果| runner["ModelRunner"]
    runner --> cpu["CPU<br/>FP32 参考 · W8A8 批量推理"]
    runner --> gpu["CUDA<br/>FP32 / FP16 / BF16 · GPU Greedy"]
    runner -->|分页后端| kv["KVManager<br/>页池 · 序列页表 · 追加事务"]
    kv --> cache["ExactPrefixCache<br/>页级 Trie · LRU · 历史快照"]
```

每次 `Engine::step()` 开始时，引擎从等待队列补入请求。调度器决定执行顺序和 token 预算，ModelRunner 恢复可复用的 KV，再计算剩余输入。预填充（Prefill）完成或解码（Decode）成功后，引擎返回生成事件。如果启用了前缀缓存，引擎会在返回前发布已处理的历史。刚采样的 token 要到下一次前向计算后才有可复用的 KV。

例如，每页容纳 16 个 token 时，一条 41 个 token 的提示若命中前 38 个，就能复用两个完整页和第三页的前 6 个位置。引擎在追加前复制共享尾页的有效部分，**只需为剩余 3 个 token 执行 Prefill**。

| `--backend` | 计算路径 | KV 存储 | 跨请求组批 | 前缀缓存 |
| --- | --- | --- | --- | --- |
| `cpu`（默认） | FP32 参考实现 | 分页 | 不支持 | 可选 |
| `cpu-w8a8` | W8A8，分组大小 64 | 每请求独立连续分配 | 支持 | 不支持 |
| `cpu-w8a8-paged` | W8A8，分组大小 64 | 分页，分段 Attention | 支持 | 可选 |
| `cuda` | FP32，cuBLAS SGEMM | FP32 设备分页 | 支持 | 可选 |
| `cuda-fp16` | FP16 权重与矩阵输入，FP32 累加 | FP16 设备分页 | 支持 | 可选 |
| `cuda-bf16` | BF16 权重与矩阵输入，FP32 累加 | FP16 设备分页 | 支持 | 可选 |

表中的前缀缓存默认关闭。单机 CPU 或单 GPU 可通过 Python IPC 或 [OpenAI 兼容 HTTP 服务](miniprefix/apps/README.md#http-服务)接收请求。客户端每轮提交完整对话，服务支持贪心解码、温度与 Top-p 采样、流式输出和断连取消。当前没有自动会话存储或抢占重算。

## 核心特性

- **连续批处理（Continuous Batching）**在每轮开始时补入新请求。调度器优先安排 Decode，再用剩余预算分块处理长提示（Chunked Prefill）。默认预算固定，也可根据执行耗时和请求等待时间动态分配。[调度策略与统计](miniprefix/src/scheduler/README.md)
- **分页 KV 管理器**按提示长度和最大生成长度预约容量。多个请求共享的完整页只计一次，部分尾页则为每个请求预留写时复制（COW）空间。追加失败时回滚页表并释放新页。[容量准入](miniprefix/docs/capacity_admission.md) · [COW 事务](miniprefix/docs/partial_page_cow.md)
- **精确前缀缓存（Prefix Cache）**沿完整历史匹配最长公共前缀，命中可停在页内。已复用的 token 不占本轮计算预算。即使提示完全相同，也会保留最后一个 token 重算 logits。[匹配与淘汰](miniprefix/docs/partial_prefix_cache.md)
- **CPU W8A8 算子**将多个请求的投影合并为逐层批量 GEMM，支持 AVX-VNNI 微内核。Attention 按请求和 GQA 查询头并行，每个请求保留独立的位置与历史。[批量 Decode](docs/benchmarks/cpu-batched-decode/README.md) · [分段 Attention](docs/benchmarks/segmented-attention/README.md)
- **共享 CPU 线程池**允许多个独立的 `DecodeContext` 并发提交投影和 Attention 任务。提交线程计入池的并行上限，空闲线程可立即接手其他请求。支持 Linux 绑核与 macOS QoS 偏好。[调度机制与并发实测](docs/benchmarks/shared-thread-pool/README.md)
- **CUDA 混合批次**将 Prefill 和 Decode 的 token 行合并给 cuBLAS 做矩阵乘法，因果 Attention 按各自页表寻址。纯贪心批次在 GPU 选取 token，每个输出行只回传一个 ID。需要随机采样的批次回传 FP32 logits 到 C++ 引擎。[混合批次](miniprefix/docs/acceptance/packed-prefill-review.md) · [GPU Greedy](miniprefix/docs/acceptance/gpu-greedy.md)
- **CUDA 混合精度**在加载时转换权重，通过 `cublasGemmEx` 执行投影和输出头。残差、RoPE、在线 Softmax 与 logits 保留 FP32。两条半精度路径共用 FP16 分页 KV，页数相同时，KV 预留空间和等长尾页复制量都减半。[精度分工与 Tensor Core 验证](miniprefix/docs/cuda_precision.md)
- **CUDA Graph Decode** 可按批量大小缓存并重放前向计算。每步更新 token、位置和页表地址，支持请求换序、跨页写入和共享尾页 COW。通过 `--cuda-graphs` 开启。[捕获边界与 CUPTI 实测](miniprefix/docs/cuda_decode_graphs.md)

## 关键量化指标

CPU 为 Intel Core i9-13980HX，GPU 为 RTX 4070 Laptop。各组独立进行同机对照，模型计算、客户端延迟和设备复制分别计时。历史数据见 [GitHub 归档](docs/benchmarks/README.md#archived-measurements)，混合精度实验可用仓库内的脚本复测。

### Qwen2.5-1.5B-Instruct 的 CUDA Graph Decode

RTX 4070 Laptop 8 GB 上，三个后端均开启 CUDA Graph，关闭前缀缓存。每个请求输入 39 个 token，贪心生成 16 个 token。每种配置独立测两组，每组预热 2 轮、测量 10 轮，取合并后 20 轮的 TPOT 中位数。表中吞吐只统计首 token 之后的 Decode，包含本地 IPC。

| 后端 | 设备权重（MiB） | KV 池（MiB） | 单请求 TPOT（ms） | 单请求 Decode（tok/s） | 4 请求合计 Decode（tok/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cuda` | 5,888.80 | 28 | 30.18 | 33.13 | 125.69 |
| `cuda-fp16` | 2,944.40 | 14 | 16.34 | **61.19（1.85×）** | **224.23（1.78×）** |
| `cuda-bf16` | 2,944.40 | 14 | 18.08 | 55.32（1.67×） | 218.80（1.74×） |

三种精度在固定序列的 16 个位置上均与 Transformers FP32 的 Top-1 一致。各后端依次启动，排除了启动时可用显存小于权重大小的一组 FP32 数据。权重和 KV 占用减半，带宽对加速的贡献仍需硬件计数器验证。[模型接入、复测命令与分组数据](miniprefix/docs/qwen2.md)

### SmolLM2-135M 的 CUDA 混合精度与首 token 延迟

以下各节为 SmolLM2 的历史验收记录，测量时共享输出头仍有独立的设备副本。该组使用逐算子提交方式（Eager），每页 16 个 token，共 128 页。4 个请求同时到达，每条输入 32 个 token、输出 16 个 token。关闭前缀缓存，每种精度预热 2 轮、交替测量 30 轮。延迟包含本地 IPC，排除加载与分词。[实验方法、单请求对照和 CUPTI 记录说明](miniprefix/docs/cuda_precision.md)

| 后端 | 设备权重（MiB） | KV 池预留（MiB） | TTFT 中位数（ms） | TPOT 中位数（ms） | 输出吞吐中位数（tok/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cuda` | 621.13 | 90 | 11.74 | 8.65 | 449.50 |
| `cuda-fp16` | 310.57 | 45 | 9.02 | 8.44 | 472.56 |
| `cuda-bf16` | 310.57 | 45 | 8.96 | 8.48 | 469.72 |

设备权重和 KV 池各缩小 **50%**，TTFT 中位数分别降低 **23.1% 和 23.6%**。吞吐波动较大，逐轮与 FP32 配对后，吞吐比中位数分别为 0.97× 和 0.99×，未观察到稳定加速。另用 48 个固定预测位置比较 logits，FP16 和 BF16 与 FP32 的 Top-1 分别一致 48 次和 47 次。

### CUDA Graph 对 Decode 吞吐的影响

保持上表的四请求负载，另做 30 轮六组配对实验，同轮重测 Eager 和 Graph。下表的 TPOT 和吞吐均为中位数，最后两列取逐轮吞吐比的中位数。

| 精度 | Eager → Graph TPOT（ms） | Eager → Graph 输出吞吐（tok/s） | Graph / 同精度 Eager | Graph / FP32 Graph |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 7.98 → 5.32 | 499.87 → 718.63 | 1.44× | 1.00× |
| FP16 | 7.96 → 4.28 | 506.13 → 896.51 | 1.74× | **1.25×** |
| BF16 | 7.97 → 4.33 | 507.77 → 882.93 | 1.73× | **1.23×** |

FP16 的主机前向提交时间从 6.33 降至 0.19 ms。独立 CUPTI 追踪中，每步仍执行 454 个 GPU 内核，流内核间间隙占比从 52.82% 降至 2.28%。结果支持发射与调度开销限制了小批量 Decode，实际显存带宽利用率仍待测量。Graph 默认关闭，首次捕获成本不计入稳态数据。[正确性、计时范围和复现方法](miniprefix/docs/cuda_decode_graphs.md)

### CPU 量化对吞吐与内存的影响

[CPU Decoder 基准](docs/benchmarks/cpu-acceptance/README.md)使用 4 线程、15 篇文本，每篇预填充 32 个 token 后追加 64 步。吞吐只计预热后的模型计算。W8A8 使用 INT8 投影权重和激活，模型载荷包含打包投影、FP32 embedding 和归一化权重，FP32 KV 另计。

| 指标 | FP32 | W8A8 | 变化 |
| --- | ---: | ---: | ---: |
| Prefill 吞吐（tok/s） | 238.61 | 336.10 | 1.41× |
| Decode 吞吐（tok/s） | 26.64 | 66.83 | **2.51×** |
| 模型载荷（MiB） | 621.13 | 244.40 | **减少 60.7%** |
| 在线打包至首次推理的进程峰值工作集（MiB） | 1,140.36 | 762.19 | 减少 33.2% |

量化也会改变输出。在同一组 1,801 个预测位置上，W8A8 与 FP32 的 Top-1 一致率为 93.67%，困惑度从 15.770 升至 15.968。[原始汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-acceptance/summary.csv)

### Prefix Cache 命中与首 token 延迟

[CUDA FP32 单请求复测](miniprefix/docs/acceptance/partial-prefix-benefit-cuda-confirm.md)每页 16 个 token，每次输出 8 个 token。下表分别统计热缓存命中的请求数和每条提示复用的 token 数。首 token 延迟（TTFT）包含本地 IPC，排除加载、分词和热缓存准备时间。

| 负载 | 热缓存请求命中率 | 复用 / 输入 token | 关闭缓存 TTFT 中位数 | 热缓存 TTFT 中位数 | 配对加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 相同提示 | 6/6（100%） | 30/31（96.8%） | 18.98 ms | 8.47 ms | 2.372× |
| 多轮续接 | 6/6（100%） | 38/41（92.7%） | 27.42 ms | 9.41 ms | **2.984×** |
| 页内分叉 | 6/6（100%） | 17/31（54.8%） | 19.16 ms | 11.64 ms | 1.443× |
| 无共享前缀 | 0/6（0%） | 0/31（0%） | 18.22 ms | 17.41 ms | 0.995× |

加速比先按轮计算「关闭缓存 TTFT ÷ 热缓存 TTFT」，再取中位数。前三组构造的请求全部命中，但页内分叉只跳过约一半输入的计算。无共享前缀时未观察到加速。[逐请求数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/partial-prefix-benefit-cuda-confirm.json)

### Chunked Prefill 的预算对 Decode 尾延迟的影响

[CPU W8A8 分页调度实验](docs/benchmarks/cpu-scheduling-acceptance/README.md)比较**固定预算与动态预算**，两组都启用分块。并发上限 8，合并 48 和 128 请求/秒两档，每组 192 个请求。每条请求生成 12 个 token，平均每个输出 token 的耗时（TPOT）取首末 token 时间差除以 11，再跨请求统计 P95。

| 缓存条件 | 固定预算 TPOT P95 | 动态预算 TPOT P95 | 降幅 | TTFT P95（固定 → 动态） |
| --- | ---: | ---: | ---: | ---: |
| 关闭 | 129.8 ms | 70.5 ms | **45.7%** | 4,559 → 5,454 ms |
| 共享 17 个前缀 token | 172.3 ms | 67.4 ms | **60.9%** | 6,370 → 4,634 ms |

动态预算在两组中都降低了 Decode 尾延迟，但关闭缓存时首 token 等待更长。引擎默认使用固定预算。实验设置 `MINIPREFIX_DECODE_TARGET_US=65000`，调度器据此将含 Decode 的单步执行时间尽量控制在 65 ms 内。[高负载原始汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-scheduling-acceptance/high.csv)

### CUDA 合并写时复制（Merged CUDA COW）

在多轮热缓存负载下，8 次尾页 COW 共复制 3.955 MiB。CUDA 后端将每层的有效数据作为一行，跨 30 层对 K、V 各提交一次 `cudaMemcpy2DAsync`。合并前后复制字节数相同。[实现](miniprefix/docs/merged_cuda_cow.md) · [同机对照](miniprefix/docs/acceptance/merged-cow-review.md)

| 指标 | 逐层复制 | 跨层合并 | 变化 |
| --- | ---: | ---: | ---: |
| 8 页复制 API 调用次数 | 480 | 16 | 每页 60 → 2 次 |
| CUDA event 复制区间中位数 | 6.925 ms | 0.454 ms | **减少 93.4%** |

复制区间来自 3 轮独立 profiling，包含提交间隙。另 6 轮无插桩测量中，该负载的单请求输出吞吐配对比中位数为 **1.49×**，其他负载收益有波动。

## 快速开始

以下命令在仓库根目录执行，需要 C++17 编译器、CMake 3.20+ 和 Ninja。Windows 请使用已初始化的 MSVC 开发者终端。示例显式开启 MiniPrefix 和本机指令集优化，构建和原生测试无需模型权重。

```sh
cmake -S . -B build-serve -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_BUILD_TESTS=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON
cmake --build build-serve --parallel 4
ctest --test-dir build-serve --output-on-failure
```

在 GPU 上运行 1.5B 模型可直接参照 [Qwen2.5 模型准备、CUDA Graph 生成与 HTTP 服务](miniprefix/docs/qwen2.md)。下例使用更小的 SmolLM2-135M-Instruct，按[模型准备指南](miniprefix/docs/real_model.md#准备与运行)安装 Python 依赖并导出本地 `model.mpf` 和 tokenizer。Windows 在 Worker 路径末尾加 `.exe`。

```sh
python -m miniprefix.apps.generate --worker build-serve/miniprefix/miniprefix_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --backend cpu-w8a8-paged --prompt "What is the capital of France?" --max-new-tokens 16 --context 128 --json
```

输出包含 `text`、`ttft_ms`、`token_times_ms` 和 `stats`。CPU 示例可追加 `--threads 2 --affinity performance-first --cpu-policy adaptive`。线程数包含调用线程。FP32 默认 1 线程，W8A8 默认 4 线程，均默认不绑核。参见 [Worker 参数与 Python 配置](miniprefix/apps/README.md)。

在同一 Python 环境中启动本地对话服务，然后从另一终端请求流式输出。完整的 [OpenAI SDK 示例和参数说明](miniprefix/apps/README.md#http-服务)列出了支持的字段。

```sh
python -m pip install -r miniprefix/apps/requirements-serve.txt
python -m miniprefix.apps.serve --worker build-serve/miniprefix/miniprefix_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --backend cpu-w8a8-paged --threads 4
```

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"miniprefix","messages":[{"role":"user","content":"What is the capital of France?"}],"stream":true,"temperature":0.7,"top_p":0.9,"max_tokens":32}'
```

使用 CUDA Toolkit 12.0+ 时，在配置命令中追加 `-DTINYINFER_ENABLE_CUDA=ON` 并重新构建。以下示例使用 FP16（计算能力 ≥ 7.0）。同一份模型可切换到 `cuda-bf16`（≥ 8.0）或 `cuda`（FP32）。

```sh
python -m miniprefix.apps.generate --worker build-serve/miniprefix/miniprefix_cuda_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --backend cuda-fp16 --prompt "What is the capital of France?" --max-new-tokens 16 --context 128 --json
```

<details>
<summary>在同一个 Worker 中验证跨请求前缀复用</summary>

缓存默认关闭。单次 CLI 退出后缓存随 Worker 释放。多轮请求需要使用新的请求 ID 并提交完整历史。下面用两条仅末尾不同的 token 序列演示页内命中。

```python
from miniprefix.bindings.python.client import NativeEngine

worker = "build-serve/miniprefix/miniprefix_worker"  # Windows 加 .exe
model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
shared = list(range(100, 138))
with NativeEngine(worker, model, backend="cpu-w8a8-paged", context=128,
                  block_tokens=16, prefix_cache_blocks=32) as engine:
    for request_id, suffix in [("a", [1, 2, 3]), ("b", [4, 5, 6])]:
        engine.submit(request_id, shared + suffix, max_new_tokens=1)
        for event in engine.events():
            print(event["request_id"], event["token_id"], event["finish_reason"])
    stats = engine.stats()
    print(stats["prefix_hits"], stats["prefix_reused_tokens"])  # 1 38
    print(stats["forward_tokens"])  # 44
```

`forward_tokens` 累计实际完成前向计算并提交到 KV 的输入 token 数。第一次请求处理 41 个，第二次复用 38 个，只计算剩下的 3 个。两次请求都在采样后结束，生成的 token 没有再送入模型。

</details>

## 持续集成

[CPU CI](.github/workflows/cpu.yml) 在每次向 `main` 推送或提交 PR 时运行，也支持手动触发。
Linux GCC、macOS AppleClang 和 Windows MSVC v142 / v143 均构建 Release 并运行完整的 CPU 与 MiniPrefix 测试。Windows 开启 AVX2，覆盖 v142 的 `/fp:strict` 精度回归。

Linux 另跑启用 ASan 和 UBSan 的 Debug 构建，检测到内存泄漏或未定义行为时测试失败。GPU 执行路径仍需在对应硬件上单独验证。

每次 CI 都用 clang-format 18 和根目录的 [`.clang-format`](.clang-format) 检查全仓库中由 Git 跟踪的 C、C++、CUDA、Objective-C 和 Objective-C++ 源文件及头文件。任一文件未通过 `--dry-run --Werror` 检查都会使格式任务失败。

## 源码与文档

| 主题 | 入口 |
| --- | --- |
| 请求与调度 | [Python 客户端](miniprefix/bindings/python/client.py) · [Engine](miniprefix/src/engine/engine.cpp) · [Scheduler](miniprefix/src/scheduler/scheduler.cpp) |
| KV 与缓存 | [KVManager](miniprefix/src/kv/kv_manager.cpp) · [ExactPrefixCache](miniprefix/src/kv/prefix_cache.cpp) |
| CPU 推理 | [Runner](miniprefix/src/backend/cpu/) · [权重与执行计划](src/backend/cpu/decoder_plan.cpp) · [增量解码与组批](src/backend/cpu/incremental_decode.cpp) · [逐层前向](src/backend/cpu/decoder_forward.cpp) · [Attention](src/backend/cpu/decoder_attention.cpp) |
| CPU 投影 | [通用矩阵乘法](src/backend/cpu/matmul_kernel.cpp) · [分块 GEMV 与 Prefill](src/backend/cpu/matmul_panel.cpp) · [W8A8 与 W4A8](src/backend/cpu/w8a8_kernel.cpp) · [量化指南](docs/cpu-quantized-inference.md) |
| CUDA 推理 | [请求、KV 与 Graph 回放](miniprefix/src/backend/cuda/llama_runner.cu) · [权重上传与前向](miniprefix/src/backend/cuda/llama_forward.cu) · [设备内核](miniprefix/src/backend/cuda/llama_kernels.cuh) · [分页 Attention](miniprefix/src/backend/cuda/attention.cuh) |
| 正确性与压测 | [多轮 Transformers 对照](miniprefix/tools/verify_generation_history.py) · [原生引擎压测](miniprefix/docs/long_running_stress.md) · [持续到达实验](miniprefix/docs/acceptance/sustained-arrivals.md) |

### 底层基础设施与历史演进

Serving 的开发入口是 [MiniPrefix](miniprefix/README.md)。[早期调度原型](legacy/serving_scheduler/README.md) 仅用于复现旧实验和验证抢占重算等算法，默认关闭。CI 通过 `-DTINYINFER_BUILD_LEGACY_SERVING=ON` 保留兼容性回归，普通示例构建不再生成旧 Worker。

MiniPrefix 复用 TinyInfer 的 Tensor、内存管理和 CPU 算子，通过 ModelRunner 直接执行增量推理，无需先构造静态计算图。早期的 [Core Graph Runtime](docs/architecture/architecture.md)、[受限 ONNX 导入](docs/architecture/onnx_compatibility.md)、[静态图优化](docs/architecture/graph_optimizer.md)和[后端验收记录](docs/acceptance/)可从[文档索引](docs/README.md)继续查阅。
