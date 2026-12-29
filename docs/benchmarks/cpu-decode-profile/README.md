# P11.6.3 · W8A8 批量 Decode 分层剖析与线程选择

## 测量设计

沿用 [P11.6.2](../cpu-batched-decode/README.md) 的 SmolLM2-135M-Instruct 模型、Windows
i9-13980HX、MSVC Release、W8A8 G64 和 4 线程池。将三个问题分开测量。

- [Worker 配对测试](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-profile/runs.csv) 用 `1b0a693` 的 Worker 和本阶段版本交替运行。
  两个常驻进程加载后固定在 `0x55`，关闭计时探针和前缀缓存。分页 KV 每页 16 Token。
  每个批量先预热，再交替测量 8 轮。每轮 16 Token 提示、24 步纯 Decode。
  检查每步事件、生成 ID、批量、回退和释放。TPOT 是每步耗时，含 Worker 通信和采样。
  吞吐为 B × 步数 / 总时间。有效 GB/s 为吞吐 × 142,884,864 / 1e9，
  表示逻辑权重处理量，无法换算为物理 DRAM 读写量。
- [逐层剖析](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-profile/layers.csv) 使用独立 Dense Decoder，固定同一组 Token 和 16 Token 历史，
  每种模式预热 2 步，测量 8 步。每个批量分别记录联合派发和独立派发。
  `layer=-1` 包含 embedding、最终归一化、LM Head 和校验，其余行对应 30 个 Transformer 层。
  CSV 时间单位为 ns，各列为同一层 8 步的中位数。最后八列是各投影的请求线程数。
  分层探针和 Worker 的 KV 布局、计时边界不同，不能用分层时间之和反推 Worker TPOT。
- [微内核配对测试](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-profile/micro.csv) 固定单个逻辑核。每次处理一组深度 64 的预交错权重，
  输出宽度 1536，输入行跨度 576。两条路径交替执行，逐次检查结果。预热 2 轮，
  实测 11 轮，每轮 500 次。该测试主要测缓存内计算，不能直接预测完整模型加速比。

## 微内核

原有 K4 预交错内核用两个输入行共享 32 列权重。新增 AVX-VNNI 路径分两次计算
4×16 块，四行共享权重和偏移校正项。将激活字节最高位翻转得到无符号 x+128，
每组按下式还原原始 INT32 点积。

```text
sum(x*w) = sum((x+128)*w) - 128*sum(w)
```

最大的 G128 组中，偏移后的累积绝对值不超过 128 × 255 × 127，远小于 INT32 上限。
整数域内完成修正后沿用原有浮点缩放顺序，无额外持久化权重或重排。
尾部 1 到 3 行继续用原有内核。单行 GEMV、AVX2 和标量回退保留原路径。
该微内核也会被预交错 W8A8 多行 Prefill 使用，本报告只测 Decode 性能。

| B | 原内核 µs | 新内核 µs | 逐轮加速比中位数 |
|---:|---:|---:|---:|
| 4 | 9.32 | 7.24 | 1.34× |
| 5 | 10.76 | 7.44 | 1.34× |
| 8 | 17.51 | 12.18 | 1.45× |
| 16 | 46.36 | 37.44 | 1.33× |

## 线程选择

首轮按每线程约 1 Mi 次整数乘加扩大线程组。[首轮数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-profile/initial.csv) 中 B=4 的吞吐
中位数从 193.20 降至 178.49 tok/s。[第二轮](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-profile/threshold.csv) 增加 4 Mi 次乘加的总工作门槛，
B=4 仍从 208.13 降至 192.46 tok/s。两轮探索各测 6 轮，每轮 12 步，不能与最终结果直接混合。
最终保留该门槛并让 B≤4 继续使用原有线程组，减少小批次唤醒和同步。
联合派发对 QKV、Up/Gate 各自求和，独立派发按单矩阵估算。

- 工作量为 B × K × N。自动扩展受线程池大小、最大成员的 64 列块数及 8 线程上限约束。
  如果减少线程后最忙线程的列块数不变，选更少的线程。
- 已校准的 GEMV 线程数作为下限。手动配置最后解析，保留联合组覆盖语义。
  仅启用 ProjectionScheduler 的多请求 W8A8 GEMM 使用这项策略。
  门槛来自本机短历史负载，未对其他 CPU、长上下文或更大线程池做最优性验证。
- `DecodeBatchWorkspace::decode(rows, &trace)` 可选收集 `DecodeBatchProfile`。
  计时结果随事务成功发布。联合组报告共同的墙钟耗时，拆开派发才能独立测量 Q/K/V 和 Up/Gate。
  `quantize`、`joint_qkv`、`joint_up_gate` 和各单项投影均包含在对应阶段中，不能重复累加。
- LM Head 写入连续的 FP32 行。有限值校验使用一次类型检查和连续读取，仍逐项拒绝 NaN 和无穷大。
  最终 Worker 对照包含该改动，无法将整体收益全部归因于微内核或线程选择。

## 分层结果

下表是联合派发的单步阶段耗时中位数，单位 ms，包含对应的 A8 转换。线程列依次为
QKV、O、Up/Gate、Down、Head。RoPE 计时还包含新增 KV 的分发行拷贝。

| B | 线程 | QKV | O | Up/Gate | Down | Head | Attention | SwiGLU |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1/1/1/1/4 | 1.28 | 0.76 | 4.18 | 2.01 | 1.43 | 0.89 | 0.53 |
| 2 | 1/1/1/1/4 | 1.76 | 1.12 | 5.32 | 2.82 | 1.48 | 1.97 | 1.19 |
| 4 | 1/1/1/1/4 | 2.27 | 1.37 | 6.99 | 3.73 | 1.83 | 3.96 | 2.37 |
| 8 | 4/1/4/3/4 | 3.13 | 1.83 | 6.29 | 4.49 | 2.27 | 9.86 | 5.93 |
| 16 | 4/3/4/3/4 | 2.54 | 2.34 | 5.17 | 4.27 | 1.88 | 12.82 | 8.00 |

关闭联合派发后，按相同输入重新执行。下表是各投影独立派发的时间，单位 ms，
不含激活量化。分别派发会改变线程数和同步次数，分项相加不能代表联合派发的墙钟耗时。

| B | Q | K | V | O | Up | Gate | Down | LM Head |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.85 | 0.26 | 0.26 | 0.82 | 2.12 | 2.14 | 1.97 | 1.44 |
| 2 | 1.08 | 0.31 | 0.32 | 1.07 | 2.54 | 2.62 | 2.65 | 1.59 |
| 4 | 1.20 | 0.36 | 0.38 | 1.10 | 3.14 | 3.21 | 3.04 | 1.75 |
| 8 | 1.55 | 0.46 | 0.47 | 1.31 | 3.06 | 2.74 | 3.20 | 1.97 |
| 16 | 1.73 | 0.61 | 0.60 | 2.28 | 2.89 | 2.98 | 3.49 | 2.00 |

B=16 的联合模式下，Attention 和 SwiGLU 合计约 20.82 ms，已超过五组投影阶段中位数
之和（16.20 ms）。下一步优先测跨请求 Attention 并行与向量化激活。连续输出校验
耗时约 0.38 ms。不同批量分时采集，频率和系统负载会影响结果，特别是 B=8 与 B=16
部分投影耗时反转，不能据此推断计算量随批量降低。

## 最终 Worker 对照

下表旧版为 P11.6.2，新版为 P11.6.3。吞吐、TPOT 和有效带宽分别取 8 轮中位数。
吞吐变化按两列中位数之比计算，配对变化先算每轮新旧之比，再取中位数。
胜出次数指同轮新版吞吐高于旧版。40 组配对生成 Token 完全一致，未发生批量回退。

| B | 旧 tok/s | 新 tok/s | 旧 TPOT ms | 新 TPOT ms | 旧 GB/s | 新 GB/s | 吞吐变化 | 配对变化 | 胜出 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 81.98 | 85.83 | 12.20 | 11.66 | 11.71 | 12.26 | +4.7% | +4.8% | 5/8 |
| 2 | 125.53 | 139.45 | 16.00 | 14.35 | 17.94 | 19.93 | +11.1% | +13.1% | 8/8 |
| 4 | 187.41 | 206.76 | 21.35 | 19.35 | 26.78 | 29.54 | +10.3% | +5.8% | 7/8 |
| 8 | 246.79 | 288.37 | 32.42 | 27.75 | 35.26 | 41.20 | +16.8% | +12.4% | 8/8 |
| 16 | 270.62 | 362.92 | 59.12 | 44.19 | 38.67 | 51.86 | +34.1% | +26.6% | 8/8 |

B=16 的吞吐和延迟改善最大。B=8 的平均每 Token 延迟中位数为 27.75 ms，
适合优先验证有 30 ms 平均 TPOT 目标的负载。B=1 和 B=2 的 Decode 都不进入四行内核，
也不新增线程，不能将差异归因于 GEMM。此次测试没有模拟持续到达或长上下文，
单机 8 轮结果也无法预测尾延迟。

## 验收和复现

Windows Release 全量 CTest 64/64，WSL Ubuntu 22.04 核心 CTest 8/8，Python 单测 35/35。
两平台分别运行 `sweep`，各有 540 行、每行 49,152 个 FP32 logits 与同平台逐请求路径
逐字节相同。位置与判定记录与[前一阶段](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batched-decode/positions.csv)一致。
覆盖 Dense、分页、部分页前缀、COW、批次伸缩和不同历史长度。另有对标量参考实现的
G32/G64/G128、奇数行、尾列、正负极值检查，以及手动线程覆盖、失败回滚和计时发布检查。

按 P11.6.2 文档准备模型和基准构建。先保存 `1b0a693` 构建的 Worker 到
`build-decode-native/p1162-worker.exe`。在启用 MSVC 开发环境的 PowerShell 中执行以下命令。
亲和性掩码对应本机，其他机器需确认核分布。分层程序输出每步原始记录，报告 CSV 以
`batch,joint,layer` 分组逐列取中位数。表中阶段值则先在每步内跨层相加再取中位数。

```powershell
cmake --build build-decode-native --target miniprefix_decode_profile miniprefix_worker miniprefix_quantized_compare
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe $model docs/benchmarks/int4-objective/samples.txt sweep | Set-Content positions.csv -Encoding ascii
if ($LASTEXITCODE) { throw "logits mismatch" }
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1162-worker.exe build-decode-native/miniprefix/miniprefix_worker.exe $model runs.csv --weight-bytes 142884864 --reference-name P11.6.2 --worker-name P11.6.3 --trials 8 --steps 24
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_decode_profile.exe','$model','docs/benchmarks/int4-objective/samples.txt'],stdout=open('profile.csv','w')); pin(p,0x55); exit(p.wait())"
cl /nologo /EHsc /O2 /std:c++17 /arch:AVX2 /Fobuild-decode-native/micro.obj /Febuild-decode-native/micro.exe benchmarks/w8a8_rows.cpp
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/micro.exe'],stdout=open('micro.csv','w')); pin(p,1); exit(p.wait())"
```
