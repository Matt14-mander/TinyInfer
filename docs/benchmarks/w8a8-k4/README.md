# P10.5.2 · W8A8 INT8 权重预交错

## 用法和边界

```cpp
using namespace tinyinfer::cpu;
auto model = load_mpfx_decoder("model-g128.mpfq", 256);
model.plan.preinterleave_w8a8();
auto ctx = model.plan.create_context();  // 自动启用 W8A8
auto logits = ctx.prefill({1, 123, 567});
auto next = ctx.decode(42);
```

- 预交错是一次性、显式的内存布局转换。可以用于离线 MPFQ、在线 INT8 MPFX 和量化 Llama 图。输入嵌入、归一化与混合精度 FP32 输出头不改动。既有 MPFQ 文件保持原格式，不保存本机执行布局。
- 首次转换必须在单线程独占计划时调用，不能与复制计划、创建上下文或推理并发。已有计划副本或存活上下文时拒绝首次转换。已准备的计划可重复调用、共享和创建多个上下文。已转换的计划只允许 W8A8，可以在空上下文上选择可用的 Scalar、Avx2 或 AvxVnni 内核。需要 W8A32 时使用普通计划。
- 原始布局在每个 64 列面板内沿 K 分组。K4 在各组原有的字节范围内按 32 列分块，每个完整块按 [深度/4,32,4] 存储。同一输出列的四个连续权重恰好放进一个 32 位字。准备时使用上限 8 KiB 的栈缓冲，原地覆盖，权重与 Scale 的地址、数量不变。最后不足 32 列的部分紧凑存为行主序，深度不能被 4 整除的尾组整组沿用原始顺序。
- 完整块推理时直接读取自然列顺序的权重。单行完整面板同时计算两组 32 列，多行路径每次复用两行。原先每组重复的重排、输出列还原和 Prefill 的 4 KiB 重排缓冲从 K4 路径移除。标量内核可直接读取同一布局。

## 验收方法

Windows、MSVC Release、i9-13980HX，原生 AVX2 构建自动选择 AVX-VNNI。SmolLM2-135M-Instruct，MPFQ G128 INT8 输出头，容量 72，分块 32。两个独立计划从同一文件加载，共用一个 Hybrid 线程池。仅 K4 计划执行预交错。计时排除加载、准备、建上下文和比较结果。

使用 [P10.5.1](../activation-pair/README.md) 的英文、中文、Python 文本和同轮配对方法。每个长度、线程配置各 12 对数据，交替先后顺序，另有两轮分阶段诊断。Decode 使用提示之后的 8 个真实 token，报告每步平均耗时的中位数。配对加速为 Panel64/K4 耗时比的中位数，与两列中位数直接相除可能不同。原始记录见 [pair.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a8-k4/pair.csv)。

| 线程 | 提示 | Prefill ms 原 → K4 | 配对加速 | Decode ms/步 原 → K4 | 配对加速 | K4 更快次数 Prefill / Decode |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 41.04 → 39.47 | 1.134× | 19.86 → 15.94 | 1.180× | 9 / 12 |
| 1 | 32 | 196.01 → 189.56 | 1.017× | 29.06 → 27.09 | 1.026× | 7 / 8 |
| 1 | 64 | 388.83 → 382.23 | 1.037× | 30.76 → 28.39 | 1.005× | 8 / 6 |
| 16 | 8 | 36.70 → 36.33 | 1.010× | 19.81 → 18.51 | 1.081× | 7 / 12 |
| 16 | 32 | 112.95 → 115.28 | 0.992× | 20.84 → 19.33 | 1.085× | 5 / 11 |
| 16 | 64 | 254.74 → 254.36 | 0.999× | 22.36 → 21.21 | 1.045× | 6 / 11 |

Hybrid 16 的 Decode 在 36 对中快了 34 次。32 token 组的独立分阶段中位数显示，Decode 每步 FFN 从 9.87 降至 9.17 ms，QKVO 从 5.49 降至 5.15 ms，而激活量化约 0.25 ms 未变。Prefill 原先就由多行分摊重排成本，多线程下收益很小，32 token 甚至略慢。单线程长提示的 Decode 波动较大，64 token 仅半数轮次更快。不能把短提示的加速外推到所有场景。

## 内存与准备开销

内存用独立进程测量，每个进程仅加载一个计划，按 ABBA 顺序交替共八次。使用 Windows PeakWorkingSetSize 分别采集加载及准备完成时、单线程 64 token Prefill 和 8 步 Decode 后的进程峰值。每种布局取 4 次中位数，未清空系统文件缓存。数据见 [memory.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a8-k4/memory.csv)。

| 指标 | Panel64 | K4 |
|---|---:|---:|
| 打包投影与 Scale | 132.6152 MiB | 132.6152 MiB |
| 含嵌入及归一化的权重 | 240.7493 MiB | 240.7493 MiB |
| 每上下文量化工作区 | 49.5 KiB | 49.5 KiB |
| 加载及准备阶段峰值 | 245.3535 MiB | 245.3594 MiB |
| 推理后进程峰值 | 249.7520 MiB | 249.7539 MiB |
| 单独计时的转换 | 无 | 29.65 ms |

转换不增加常驻权重字节数。进程峰值差异在页级波动范围。按 Hybrid 16、32 token 组的 Decode 延迟中位数粗估，若只计算 Decode 的节省，每个计划累计约 20 步可摊销准备成本。实际回收时间受提示长度、并发、频率及调度波动影响。

## 数值检查

相同历史下的 9 个 Prefill 末位和 72 个 Decode 位置各检查 49152 个 FP32 logits，共 3981312 对数值。两种布局逐字节一致，最大绝对误差、MAE 和 RMSE 均为 0，Top-1 为 81/81。所有计时及跨线程输出均与相应的单线程预热结果逐字节对齐。另用 P10.5.1 的旧可执行程序和 K4 路径比较 54 组确定性输入输出，SHA-256 均为 `400ae5b6afe5b0e164d0331ba8e603503f80a8fdbb6b99cc84b1ebc8accf514e`。这是同一 W8A8 精度下的布局等价性验证。

## 复测

```powershell
$d='build-decode-native'
$q='build-miniprefix-models/smollm2-135m-instruct/model-g128.mpfq'
cmake --build $d --target tinyinfer_activation_bench tinyinfer_checkpoint_bench tinyinfer_packing_bench
& "$d/benchmarks/tinyinfer_activation_bench.exe" $q docs/benchmarks/int8-quality/samples.txt --layout | Set-Content -Encoding ascii "$d/pair.csv"
if ($LASTEXITCODE) { throw 'layout or logit check failed' }
python docs/benchmarks/activation-pair/analyze.py --layout "$d/pair.csv"

'mode,packed_bytes,workspace_bytes,load_peak_bytes,run_peak_bytes,load_ms,prepare_ms' | Set-Content "$d/memory.csv" -Encoding ascii
foreach ($key in 'panel64','k4','k4','panel64','panel64','k4','k4','panel64') {
    & "$d/benchmarks/tinyinfer_checkpoint_bench.exe" $key $q | Add-Content "$d/memory.csv" -Encoding ascii
    if ($LASTEXITCODE) { throw 'memory run failed' }
}
python docs/benchmarks/w8a8-k4/memory.py "$d/memory.csv"
```

额外的跨构建校验使用 P10.5.1 留存的 tinyinfer_packing_bench 执行 `model.mpfq --offline old.bin auto`，新程序执行 `model.mpfq --offline new.bin k4`。两个输出路径均需尚不存在。二进制文件不纳入版本控制。
