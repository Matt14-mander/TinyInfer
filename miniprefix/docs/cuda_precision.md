# MiniPrefix CUDA 混合精度

同一个 CUDA Worker 可以从一份 FP32 `model.mpf` 启动三种 Runner。
现有的 `--backend cuda` 保持 FP32。要降低权重和 KV 的显存占用，可在启动时选择以下两种混合精度。

| Worker 后端 | C++ 枚举 | 设备权重与 GEMM 输入 | GEMM 累加与输出 | 分页 KV | Runner 要求 |
| --- | --- | --- | --- | --- | --- |
| `cuda` | `CudaPrecision::FP32` | FP32 | FP32 | FP32 | 沿用 FP32 构建配置 |
| `cuda-fp16` | `CudaPrecision::FP16` | FP16 | FP32 | FP16 | 计算能力 ≥ 7.0 |
| `cuda-bf16` | `CudaPrecision::BF16` | BF16 | FP32 | FP16 | 计算能力 ≥ 8.0 |

## 运行和复测

按[模型准备指南](real_model.md#准备与运行)导出 SmolLM2-135M-Instruct。
以下命令从仓库根目录运行，需要 CUDA Toolkit 12.0+、CMake、Ninja 和 C++17 编译器。
示例中的 `89` 对应本次测试设备，请按 GPU 调整。Windows 请在开发者终端中运行，并给可执行文件加上 `.exe`。

```sh
cmake -S . -B build-mixed -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_ENABLE_CUDA=ON -DTINYINFER_CUDA_REQUIRE_DEVICE=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DTINYINFER_BUILD_TESTS=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON
cmake --build build-mixed --parallel 4
ctest --test-dir build-mixed --output-on-failure
python -m miniprefix.apps.generate --worker build-mixed/miniprefix/miniprefix_cuda_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --backend cuda-bf16 --context 128 --prompt "What is the capital of France?" --max-new-tokens 16 --json
```

[对照脚本](../benchmarks/cuda_precision.py)需要 NumPy、支持 BF16 的 GPU，以及能同时容纳三个 Worker 的可用显存。
它保存模型和 Worker 的 SHA-256、配置、逐轮延迟与吞吐、数值误差和内存计数。

```sh
python -m miniprefix.benchmarks.cuda_precision --worker build-mixed/miniprefix/miniprefix_cuda_worker --model-dir build-miniprefix-models/smollm2-135m-instruct --repeats 30 --output benchmark-results/cuda-precision.json
```

## 从权重到 KV

1. [Runner](../src/backend/cuda/llama_runner.cu) 在加载时逐个转换权重，拒绝转换后非有限的值。共享嵌入模型的输出头通过 cuBLAS 转置参数复用同一份设备权重。权重和层绑定在各次前向间复用。
2. FP32 使用 `cublasSgemm` 与 `CUBLAS_PEDANTIC_MATH`。混合精度使用 `cublasGemmEx` 和 `CUBLAS_DEFAULT_MATH`。矩阵输入类型为 `CUDA_R_16F` 或 `CUDA_R_16BF`，计算类型为 `CUBLAS_COMPUTE_32F`，输出类型为 `CUDA_R_32F`。此规则覆盖 Q、K、V、O、Gate、Up、Down 和输出头。
3. 残差、RMSNorm 归约、RoPE 和 [Attention](../src/backend/cuda/attention.cuh) 的在线 Softmax 与加权求和使用 FP32。RMSNorm、Attention、SwiGLU 在写出下一次矩阵输入时完成类型转换。Gate 和 Up 都读完归一化结果后，SwiGLU 复用该缓冲区，避免逐投影启动转换内核。
4. K 完成 RoPE 后与 V 一同写入 FP16 页，Attention 直接读页并转回 FP32 计算。两种混合精度的 KV 都受 FP16 数值范围限制。若最终 logits 出现非有限值，Runner 拒绝提交并回滚。诊断接口返回 FP32 logits，生成接口在 GPU 上做 Greedy，每个输出行只回传一个 token ID。

## SmolLM2 历史实测结果

以下实验在输出头仍有独立转置副本时完成。当前实现的显存统计和 1.5B 模型对照见 [Qwen2.5](qwen2.md)。

本次使用 Windows、RTX 4070 Laptop、驱动 555.97、CUDA 12.5.1、MSVC 14.29、Release、`89-real`。
模型文件 SHA-256 为 `fe826f487690854ac806197b60edffc2c76c6c446eede6b188e47763deae7aef`。

### 显存和复制

| Runner 统计项 | FP32 | FP16 | BF16 |
| --- | ---: | ---: | ---: |
| 设备权重与一次性上传量，各自的字节数 | 651,306,240 | 325,653,120 | 325,653,120 |
| KV 池预留字节 | 94,371,840 | 47,185,920 | 47,185,920 |
| 在用 KV 峰值字节 | 8,847,360 | 4,423,680 | 4,423,680 |
| 工作区字节 | 4,032,528 | 3,983,376 | 3,983,376 |

每个 token 的 KV 字节数为 `2 × 30 层 × 3 个 KV 头 × 64 维 × 元素字节数`。
FP32 为 45 KiB，FP16 为 22.5 KiB。每页 16 个 token，共 128 页，容量同为 2,048 个 token。
[共享尾页复制](merged_cuda_cow.md)仍对 K、V 各提交一次二维复制，按有效 token 数计费。
权重与 KV 各减半不代表进程总显存或实测 DRAM 流量减半。表中未包含 CUDA 上下文、cuBLAS 内部资源和页表。

另用第一条英文样本的前 41 个 token 验证跨请求复用。将前 38 个 token 发布到缓存后释放原请求，
新请求复用两页和第三页的 6 个位置，再追加 3 个 token。三个后端都只复制一次尾页。
FP32 的 `cow_bytes` 为 276,480，两种混合精度均为 138,240。各后端的 49,152 个 logits
与同精度、同样分两段计算的独立请求逐项一致。释放请求并清空缓存后，`live_kv_bytes` 归零。

### 固定历史的数值误差

取[固定样本](../../docs/benchmarks/int4-objective/samples.txt)前 3 条英文、中文和 Python 文本。
每条先输入 32 个 token，再逐个追加原文中的 15 个 token，在 16 个位置读取完整 logits。
三条路径都使用相同历史。每个后端共比较 48 × 49,152 个值，以 CUDA FP32 为参考。

| 后端 | Top-1 一致位置 | 平均绝对误差 | 最大绝对误差 | 逐行余弦相似度均值 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 48/48 | 0.004805 | 0.03836 | 0.99999963 |
| BF16 | 47/48 | 0.044691 | 0.35698 | 0.99998976 |

这组样本能检查投影、跨页读写和增量 Decode。自由生成一旦选择不同 token，后续输入就会分叉，不能据此推断长文本质量或困惑度。

### 本地 Serving 延迟与吞吐

三个 Worker 常驻、依次执行，每轮轮换起始后端。上下文 128，批量上限 4，单步预算 128，Prefill 分块上限 64，关闭前缀缓存。单请求使用第一条样本的前 64 个 token，四请求使用前四条样本各自的前 32 个 token。每请求生成 16 个 token，忽略 EOS。每种形状预热 2 轮、记录 30 轮，计时期间无 CUPTI 插桩或全量 logits 下载。

| 请求数 × 输入长度 | 后端 | TTFT（ms） | TPOT（ms） | 输出 tok/s | 配对吞吐比 P50 [P25, P75] |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 64 | FP32 | 10.89 | 8.37 | 116.10 | 1.000 |
| 1 × 64 | FP16 | 8.50 | 8.68 | 115.15 | 0.994 [0.926, 1.040] |
| 1 × 64 | BF16 | 8.79 | 8.72 | 114.43 | 0.960 [0.929, 1.035] |
| 4 × 32 | FP32 | 11.74 | 8.65 | 449.50 | 1.000 |
| 4 × 32 | FP16 | 9.02 | 8.44 | 472.56 | 0.971 [0.914, 1.078] |
| 4 × 32 | BF16 | 8.96 | 8.48 | 469.72 | 0.989 [0.919, 1.096] |

TTFT 从本轮首次提交前计至各请求首个 token 到达，TPOT 为各请求首末 token 间隔除以 15，二者取请求中位数。输出吞吐为该轮输出总数除以从提交到最后一个 token 到达的时间，取轮次中位数。计时包括 IPC，排除权重加载、分词和诊断。

四请求下，FP16 和 BF16 各有 27/30 轮的批内 TTFT 中位数低于同轮 FP32。吞吐比先在每轮内用混合精度吞吐除以 FP32 吞吐，再取分位数，和直接相除两列中位数有差异。两种负载的配对吞吐比四分位区间都跨过 1。当前证据支持节省显存和缩短首 token 等待时间，尚不能说明 Decode 吞吐稳定提升。

以上数据使用逐算子提交。后续[CUDA Graph 配对实验](cuda_decode_graphs.md)在保持精度与编译选项不变的条件下，分别测量提交开销和半精度收益。

### Tensor Core 路径验证

cuBLAS 根据矩阵形状、数据类型和设备选择内核，详见 [NVIDIA cuBLAS Tensor Core Usage](https://docs.nvidia.com/cuda/archive/12.5.1/cublas/index.html#tensor-core-usage)。
可选的 [CUPTI 追踪工具](../benchmarks/launch_trace.cpp)直接记录设备内核名。配置时追加 `-DTINYINFER_BUILD_BENCHMARKS=ON` 和 `-DMINIPREFIX_CUPTI_ROOT=<CUPTI 安装目录>`，确保动态库可加载。

```sh
cmake --build build-mixed --target miniprefix_launch_trace
build-mixed/miniprefix/miniprefix_launch_trace build-miniprefix-models/smollm2-135m-instruct/model.mpf greedy --fp16 > benchmark-results/trace-fp16.tsv
build-mixed/miniprefix/miniprefix_launch_trace build-miniprefix-models/smollm2-135m-instruct/model.mpf greedy --bf16 > benchmark-results/trace-bf16.tsv
```

该工具独立使用 4 个请求，每个 Prefill 8 个 token，随后 Decode 7 步，预热后记录 5 轮。
每次前向有 `30 × 7 + 1 = 211` 次投影。两种混合精度在 5 次 Prefill 中各记录 755 次 `wmma_tensorop_s161616gemm` 和 300 次 `ampere_s16816gemm`。35 次 Decode 各记录 3,185 次 `wmma_tensorop_s161616gemm` 和 4,200 次 `tensorop_s16816gemm`。内核名带有对应的 FP16 或 BF16 类型。省略精度参数的 FP32 对照出现 `ampere_sgemm` 和 `gemmSN_NN_kernel`。这些名称能确认本次选中的内核族，无法给出 Tensor Core 利用率或带宽饱和度。

## 回归检查

- [CUDA 回归](../tests/cow_test.cpp)对照 CPU FP32，覆盖独立与共享输出头、跨页命中、单次与批量 COW、Greedy、权重转换溢出、非有限结果回滚和重试。设备不满足某种精度的要求时跳过对应分支。
- [资源测试](../tests/cuda_resources_test.cpp)核对 math mode 和工作区大小。[页池测试](../tests/paged_kv_test.cpp)验证元素数、字节数以及非法宽度拒绝。
- 本机 CPU Release CTest 64/64、CUDA Release CTest 74/74 通过。独立 [Transformers FP32 多轮对照](../tools/verify_generation_history.py)通过 44 个用例，检查 196,608 个 logits。对 CUDA COW 回归执行以下检查，Compute Sanitizer 报告 0 个错误、0 字节泄漏。

```sh
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 9 build-mixed/tests/miniprefix_cow_tests --cuda --require-device
```
