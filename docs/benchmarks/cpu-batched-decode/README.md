# P11.6.2 · W8A8 跨请求 Decode GEMM

## 实现与边界

[Decoder](../../../src/backend/cpu/incremental_decode.cpp) 复用同一套 Transformer 层计算。
Prefill 的每行属于同一序列的连续位置，批量 Decode 的每行属于不同请求。
Dense 和分页 Runner 的全 INT8 投影配合 A8 激活、至少两个请求时启用新路径。
单行继续用 GEMV。其他精度组合沿用 [P11.6.1](../decode-batch/README.md) 的逐行实现。

1. Scheduler、KVManager 和 Runner 的批次顺序、容量检查、淘汰和不足时回退策略不变。
   先按输入顺序接管整个批次的追加事务，完成尾页 COW，再执行投影。
2. 共享工作区按批次高水位保存隐藏状态、残差、当前层 K/V、FFN 中间结果、A8 激活与 logits。
   扩容成功才替换旧工作区。只取前 B 行参与计算，B 不受单请求 Prefill 分块大小限制。
3. 每层的 Q、K、V 共享一次逐行分组量化。按请求位置旋转 Q/K，写回各自新增的 KV，
   逐请求读取自己的历史并计算 Attention。分页路径直接访问分段历史。
   合并 B 行执行 O、Gate/Up、Down 和最终 LM Head。Gate/Up 共用量化输入。
   QKV 和 Gate/Up 沿用联合线程派发，各自保留独立权重矩阵和缩放系数。
4. 所有 logits 通过有限值校验后才提交整批 KV 和长度。失败时逆序回滚已接管的事务，
   Runner 释放剩余预约。后续采样与前缀发布仍按 Engine 顺序执行。

## SmolLM2-135M-Instruct 实测

Windows，i9-13980HX，MSVC Release，W8A8 G64。旧版为本地提交 `d3ef943` 的 Worker。
两个常驻 Worker 各用 4 线程，加载后固定到掩码 `0x55`。分页 KV 每页 16 Token，
共 128 页，关闭前缀缓存以隔离计算收益。每批请求各输入 16 Token，一步 Prefill 后
执行 12 步同步 Decode。各规格先预热 2 步，正式测 4 轮，轮换批量顺序并交替新旧版本。
检查每步事件的顺序、生成 ID、实际批量、回退和 KV 释放。所有配对输出相同，无回退。

[原始记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batched-decode/runs.csv) 按轮计算后取各列中位数。TPOT 是批次每步耗时，即每个活跃请求
获得下一个 Token 的平均等待时间。含 Worker 通信、采样和事件返回，不含诊断命令、
加载、排队和 Prefill。吞吐为整批 Token 数除以 Decode 总时间。

| B | 旧版 tok/s | 新版 tok/s | 吞吐倍率 | 旧版 TPOT ms | 新版 TPOT ms | 旧版有效 GB/s | 新版有效 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 101.05 | 103.69 | 1.03× | 9.90 | 9.69 | 14.44 | 14.82 |
| 2 | 94.94 | 159.96 | 1.68× | 21.09 | 12.50 | 13.57 | 22.86 |
| 4 | 98.49 | 226.92 | 2.30× | 40.63 | 17.65 | 14.07 | 32.42 |
| 8 | 102.52 | 278.99 | 2.72× | 78.04 | 28.68 | 14.65 | 39.86 |
| 16 | 112.43 | 310.71 | 2.76× | 142.32 | 51.52 | 16.06 | 44.40 |

B=1 走相同的单行路径，差异在轮间波动范围内。B=8 到 16 吞吐增加约 11%，
每请求 TPOT 增加约 80%。在这组短历史、固定并发负载下，若希望平均 TPOT 在 30 ms
以内，B=8 是本次测量中吞吐最高的选择。长上下文和持续到达时需要另测。

### 带宽口径

`DecoderPlan::packed_weight_bytes()` 返回 142,884,864 字节，包含各层投影和 LM Head
的权重与缩放系数。有效带宽为该大小乘以总 tok/s，以十进制 GB/s 表示。
这是所有请求完成的逻辑权重读取量，跨行复用会提升该指标。
CSV 的 `sweep_GB_s` 将每步折算成只读一次全部投影权重，即有效带宽除以 B，
用于说明理想复用时的需求。两种口径都没有统计 KV、激活、缓存重读或硬件预取。

Windows 未发现可用的 PCM 内存采集工具，WSL 未暴露 IMC 事件。
无法据此给出推理过程的物理 DRAM 读写带宽或断言已饱和。
[独立顺序读](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batched-decode/stream.csv) 使用 256 MiB 数据和校验和，4 线程 9 轮中位数为 21.87 GB/s。
该程序使用自身的线程策略，仅作为本机参照。

## 正确性和复现

Windows 与 WSL Ubuntu 22.04 分别对 Dense 和分页执行 [逐位置对照](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batched-decode/positions.csv)。
每个平台 540 行，每行 49,152 个 FP32 logits，均与同平台独立逐请求 Runner 逐字节相同。
前 209 行/后端沿用 P11.6.1 的 17 Token 共享前缀、7 Token 页、轮换顺序和 COW 检查。
新增 61 行/后端使用 16 条不同长度的历史，批量依次为 1、2、4、8、16、8、4、2、16。
单行检查回退到独立执行。分页扩展用例另设 256 页，以覆盖 16 个完整上下文的预约。

按 [W8A8 Runner](../quantized-runner/README.md) 准备模型和构建配置。
先在 `d3ef943` 构建并保存旧 Worker 到 `build-decode-native/p1161-worker.exe`。
切换至新代码后完整重编，以下命令在项目根目录执行。更换模型时按 sweep 输出更新权重字节数。

```powershell
cmake --build build-decode-native --clean-first --target miniprefix_worker miniprefix_quantized_compare tinyinfer_decode_scaling
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe $model docs/benchmarks/int4-objective/samples.txt sweep | Set-Content positions.csv -Encoding ascii
if ($LASTEXITCODE) { throw "logits mismatch" }
./build-decode-native/benchmarks/tinyinfer_decode_scaling.exe bandwidth | Set-Content stream.csv -Encoding ascii
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1161-worker.exe build-decode-native/miniprefix/miniprefix_worker.exe $model runs.csv --weight-bytes 142884864 --mask 0x55
```
