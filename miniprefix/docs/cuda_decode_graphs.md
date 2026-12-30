# CUDA Graph 对小批量 Decode 的影响

在 RTX 4070 Laptop 上运行 SmolLM2-135M-Instruct，4 个请求各输入 32 个 token、生成 16 个 token。FP16 开启 Graph 后，按轮配对的输出吞吐达到同精度 Eager 的 **1.74 倍**。保持 Graph 开启，再把 FP32 换成 FP16，吞吐达到 **1.25 倍**。这两个比值分别衡量提交方式和精度的影响。

## 重放边界

[Runner](../src/backend/cuda/llama_runner.cu) 默认逐算子提交。C++ 可将 `make_cuda_runner` 第五个参数设为 `CudaDecodeMode::Graph`。Python 可传 `NativeEngine(..., cuda_graphs=True)`，通过 `engine.graph_stats()` 读取累计捕获次数和图启动次数。启动计数包含首次执行。原有 `EXEC_STATS` 字段保持不变。

1. 单 token 的 `append` 和 2–8 行纯 Decode 批次可用图。单行接口按输入长度选择，因此单 token 提示和完整命中后重算的最后一个 token 也可走图。多 token 单请求、混合批次和超过 8 行的批次继续走 Eager。
2. [DecodeGraphs](../src/backend/cuda/resources.cpp) 按行数缓存，最多 8 份。每个宽度先执行一次普通前向，第二次捕获并实例化，之后重放。每个 Runner 有独立的模型、精度、流和 cuBLAS handle。工作区中的缓冲区只增不减，地址替换会增加总容量。下次用图前检查容量，发生增长就丢弃旧图并重新预热。
3. 图只覆盖从 Embedding 到 LM Head 的前向计算。每步先完成页表更新与写时复制，再将 token、位置和各行页表地址上传至固定的设备缓冲区。图读取当前数据，请求顺序、上下文长度和物理页号均可变化。Greedy、结果回传、同步及 KV 提交在图外进行。
4. 捕获异常时结束流捕获，再走原有同步与 KV 回滚。显式开启后，捕获失败会报告错误。短请求和频繁扩容的负载可能难以摊薄预热与实例化开销。图实例持有的运行时资源未包含在 `device_workspace_bytes` 中。

实现参考 [NVIDIA 的 cuBLAS 图捕获说明](https://docs.nvidia.com/cuda/archive/12.5.0/cublas/index.html#cuda-graphs-support)和 [CUDA 流捕获失效处理](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-c-programming-guide/index.html#invalidation)。

## 端到端对照

Windows，RTX 4070 Laptop，驱动 555.97，CUDA 12.5.1，MSVC 14.29，Release，`89-real`。使用[精度基线](cuda_precision.md)相同的 MPFX 权重和输入样本。六个 Worker 同时常驻，按顺序独立执行。每个形状预热两轮，测量 30 轮，相邻轮反转执行顺序，每两轮轮换起点。每种形状每个 Graph 后端的计时区间都恰好启动 450 次图，额外捕获 0 次。

上下文上限 128，批量上限 4，单步预算 128，Prefill 分块上限 64，每页 16 个 token，共 128 页。关闭前缀缓存，忽略 EOS。每条请求生成 16 个 token。TTFT 从本轮开始提交到首 token 返回，TPOT 为首末 token 返回间隔除以 15。两者取请求中位数。吞吐为输出 token 总数除以提交至最后一个 token 到达的时间，取轮次中位数。计时包含本地 IPC，排除加载、分词、诊断和首次捕获。

| 请求数 × 输入长度 | 精度 | TTFT，Eager → Graph (ms) | TPOT，Eager → Graph (ms) | 输出 tok/s，Eager → Graph | 同精度 Graph / Eager，P50 [P25, P75] |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 64 | FP32 | 9.44 → 8.78 | 7.97 → 5.37 | 124.20 → 177.80 | 1.42 [1.36, 1.51] |
| 1 × 64 | FP16 | 6.75 → 6.97 | 7.84 → 4.15 | 129.12 → 228.67 | 1.80 [1.59, 1.99] |
| 1 × 64 | BF16 | 7.29 → 7.69 | 7.78 → 4.17 | 129.85 → 225.39 | 1.77 [1.63, 1.83] |
| 4 × 32 | FP32 | 9.23 → 8.88 | 7.98 → 5.32 | 499.87 → 718.63 | 1.44 [1.39, 1.57] |
| 4 × 32 | FP16 | 6.91 → 7.11 | 7.96 → 4.28 | 506.13 → 896.51 | 1.74 [1.66, 1.84] |
| 4 × 32 | BF16 | 7.03 → 7.11 | 7.97 → 4.33 | 507.77 → 882.93 | 1.73 [1.66, 1.85] |

四请求下，按同轮同提交方式的 FP32 吞吐归一化，FP16 和 BF16 在 Eager 下分别为 1.04 [0.95, 1.11] 和 1.05 [0.96, 1.11]，在 Graph 下分别为 **1.25 [1.21, 1.27]** 和 **1.23 [1.21, 1.25]**。所有比值先逐轮相除再取分位数。两种混合精度的 Graph 组在 30 轮中每轮都快于同精度 Eager。Prefill 走相同路径，TTFT 有小幅波动。

## 瓶颈证据

独立开启 `EXEC_TIMING`，排除 Prefill 后统计每轮 15 次四行 Decode 的均值，下表取 6 轮中位数。主机时间测量提交 forward 的耗时。CUDA Event 测量同一流上包住 forward 的时间，包含内核间等待。两者重叠，不能相加。完整耗时还含 Greedy、下载和同步，不含前向之前的输入上传。

| 精度 | 主机提交，Eager → Graph (ms) | 流区间，Eager → Graph (ms) | 前向至下载完成，Eager → Graph (ms) |
| --- | ---: | ---: | ---: |
| FP32 | 5.915 → 0.198 | 7.464 → 4.878 | 7.593 → 5.038 |
| FP16 | 6.328 → 0.190 | 7.235 → 3.914 | 7.365 → 4.047 |
| BF16 | 6.611 → 0.175 | 7.520 → 3.932 | 7.655 → 4.060 |

另用 [CUPTI 追踪](../benchmarks/launch_trace.cpp)测量 4 个请求各预填 8 个 token、解码 7 步的短序列。预热后观察 5 轮，每组共 35 步 Decode。每层 7 次投影、7 次显式内核调用，另有 Embedding、最终 RMSNorm、输出头和 Greedy，共 424 次源码层面的提交。实际每步有 211 个矩阵乘内核、30 个额外的 split-K 归约内核和 213 个自定义内核，共 **454 个 GPU 内核**。Graph 组的前 453 个内核关联到同一次图启动，Greedy 单独提交。

| 精度 | 每步 GPU 内核数，Eager → Graph | 流内核间间隙占比，Eager → Graph |
| --- | ---: | ---: |
| FP32 | 454 → 454 | 56.20% → 2.00% |
| FP16 | 454 → 454 | 52.82% → 2.28% |
| BF16 | 454 → 454 | 56.46% → 3.22% |

间隙占比取所有步相邻内核间隔之和除以各步 Embedding 至 Greedy 区间之和。追踪会扰动运行时间，不能由间隙直接推算端到端加速。Graph 显著缩短了主机提交与流内间隙，说明小批量下提交和调度开销掩盖了部分半精度收益。尚未测量 DRAM 带宽、Tensor Core 利用率，也未在 1B–3B 模型上验证。

两组都保留 `CUDA_R_32F` 投影输出和 `--fmad=false`。前者决定写回精度，后者限制 nvcc 编译这些自定义内核时的乘加收缩，不能据此推断预编译 cuBLAS 内核的指令选择。[nvcc 编译选项](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-compiler-driver-nvcc/index.html#fmad-fmad)

## 复现

按[CUDA 构建指南](cuda_precision.md)准备 `build-mixed` 和本地模型。端到端脚本需要 NumPy、支持 BF16 的 GPU 和足够六个 Worker 同时驻留的显存。原始结果保存在本地，包含权重与二进制哈希、预热、各轮输出和计时。

```sh
python -m miniprefix.apps.generate --worker build-mixed/miniprefix/miniprefix_cuda_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --backend cuda-fp16 --cuda-graphs --context 128 --prompt "What is the capital of France?" --max-new-tokens 16 --json
python -m miniprefix.benchmarks.cuda_decode_graphs --worker build-mixed/miniprefix/miniprefix_cuda_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --repeats 30 --output benchmark-results/decode-graphs.json
```

配置 CUPTI 后可以单独追踪。以下为 FP16 示例，BF16 用 `--bf16`，FP32 省略精度参数。

```sh
cmake --build build-mixed --target miniprefix_launch_trace
build-mixed/miniprefix/miniprefix_launch_trace build-miniprefix-models/smollm2-135m-instruct/model.mpf greedy --fp16 > benchmark-results/fp16-eager.tsv
build-mixed/miniprefix/miniprefix_launch_trace build-miniprefix-models/smollm2-135m-instruct/model.mpf greedy --fp16 --cuda-graphs > benchmark-results/fp16-graph.tsv
python -m miniprefix.benchmarks.launch_gaps benchmark-results/fp16-eager.tsv benchmark-results/fp16-graph.tsv
```

[配对脚本](../benchmarks/cuda_decode_graphs.py)逐轮检查同精度 Greedy 输出，并在独立固定历史上比较 48 个位置的全部 49,152 个 logits。三种精度分别有 2,359,296 个值与各自 Eager 完全相等。[CUDA 回归测试](../tests/cow_test.cpp)还覆盖请求换序、跨页、COW、回滚、工作区增长和超限批次。[资源测试](../tests/cuda_resources_test.cpp)覆盖中断捕获与同一条流上的重试。
