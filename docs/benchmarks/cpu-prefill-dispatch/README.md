# P11.7.4.2.2 W8A8 批量 Prefill 联合派发

Windows i9-13980HX，进程掩码 0x5555，MSVC Release，AVX-VNNI。
SmolLM2-135M-Instruct，G64 预交错 W8A8，30 层，16 Token 页，无前缀命中。
[第一轮](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-dispatch/dispatch1.csv) · [第二轮](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-dispatch/dispatch2.csv) · [各投影与配对收益](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-dispatch/summary.csv)

## 选择

- separate 沿用 [P11.7.4.2.1](../cpu-prefill-tiles/README.md) 分开投影与 Auto 分块。
- joint 为默认多线程策略。Q/K/V 共用 9+3+3 个 64 列块，Gate/Up 共用 24+24 个。
  仅合并任务编号，沿用原权重、输出和激活缓存。固定线程池下 K/V 各自的 FP32 等价权重只有 432 KiB，
  原先小于 512 KiB 阈值，串行执行。联合后可以使用 Q 的线程组。Gate/Up 每层少派发一次。
- balanced 在 joint 上尝试拆分尾块。若剩余块数能整除线程数，每份至少 8 行，则按行均分剩余块，
  每个输出元素由同一线程按原顺序累加整个 K。对 O 和 Down 的 9 块，8 线程时最重线程从 2 块降至约 1.125 块。
  行切片可能引入额外访问和微内核尾行。相对 joint 仅 8/16 组提升，组间配对降幅中位数 0.36%，保留为可选策略。

## 对照方法

每轮轮换各方案和线程数顺序。每组 2 次负编号诊断、6 次正常计时，两轮共 4 份诊断、12 对计时。
时间覆盖同步 append_batch，含 KV 操作和阶段计时，不含建模、排队、采样和后续 Decode。
Prefill 及各投影取各自中位数，投影时间含派发，QKV 和 Gate/Up 分别按组计，跨层求和。
吞吐用总行数除以 Prefill 中位耗时。paired_reduction_pct 是每对 (1 − 方案耗时 / separate 耗时) 的中位百分比，
与两组中位数之比有差别。vs_control_pct 指相对 control 列的同轮配对降幅。正值表示更快。

线程池诊断统计整个 Prefill 的并行派发。entry_ms 为每次提交到最后一个工作线程开始执行的时间之和，
与其他线程计算重叠，不能直接从总耗时中扣除。诊断不进入性能样本。16、64、≥128 行派发次数分别从
181、241、331 降为 151、211、301。最后线程入场时间仍有明显波动。

## 8 线程实测

时间单位均为 ms。完整 4/8 线程结果见汇总。

| B×L | 方案 | 入场累计 | QKV | O | Gate/Up | Down | Head | Prefill | Token/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|8×16|separate|25.99|13.27|5.98|18.50|11.49|1.37|75.59|1693|
|8×16|joint|34.86|6.69|5.20|16.05|10.68|1.39|63.74|2008|
|16×16|separate|41.22|27.00|10.75|38.52|25.83|1.84|150.84|1697|
|16×16|joint|42.86|13.56|10.10|33.18|25.08|1.61|128.97|1985|
|8×64|separate|117.84|48.73|17.69|65.32|37.45|1.50|270.75|1891|
|8×64|joint|93.21|22.04|17.60|56.64|36.88|1.49|226.13|2264|
|8×128|separate|147.29|106.11|38.26|153.21|83.44|1.65|633.25|1617|
|8×128|joint|138.46|47.81|39.99|142.14|93.01|1.64|586.82|1745|

joint 在 16 组的配对降幅为 5.50% 至 18.01%，组间中位数 11.03%。主要收益集中在 QKV。
8×128 的 Down 反而增加 9.57 ms，整批仅赢 7/12 次。短期数据不支持对尾延迟或其他 CPU 作保证。

## 256 行回退复核

固定总行数，改变请求数和长度。mixed 强制 Gate/Up 用 R4、Down 用 R5，跳过旧 Auto 的 256 行保护。
每格为 4 / 8 线程配对降幅，单位 %。

| B×L | mixed 对 separate | joint 对 separate | balanced_mixed 对 balanced |
|---|---:|---:|---:|
|4×64|+5.90 / +6.06|+12.32 / +10.74|+1.90 / +5.27|
|8×32|+1.16 / +0.32|+9.58 / +11.55|−3.17 / +9.60|
|16×16|−6.77 / −4.57|+8.37 / +14.49|+6.34 / +7.18|

旧回退在 16×16 分开派发下出现。4 线程时 Gate/Up 中位数从 34.59 增至 39.52 ms，
Down 仅从 26.19 降至 26.04 ms，诊断入场累计从 8.54 增至 13.64 ms。
8 线程时 mixed 的绝对中位数更低，但只赢 4/12 对。固定 M 后不同请求划分仍改变 Attention 工作量、
末行投影和线程唤醒时序。数据不支持把回退单独归因于某个微内核或缓存未命中。
本次未单测 joint 加强制 mixed，保留 Auto 的 256 行保护。

## 数值与复现

每次比较全部请求的 Prefill 末行和后续单步 Decode，逐字节核对独立 Dense Decoder 的 49152 维 logits。
960 个批次（含诊断）均一致，另检查派发分组与 KV 释放。这里未输出提示中间每一行。

```powershell
cmake --build build-decode-native --target miniprefix_prefill_gemm
foreach ($i in 1,2) {
    python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_gemm.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','6','dispatch'],stdout=open('build-decode-native/dispatch$i.csv','w')); pin(p,0x5555);exit(p.wait())"
}
python miniprefix/benchmarks/prefill_dispatch.py build-decode-native/dispatch1.csv build-decode-native/dispatch2.csv --output build-decode-native/summary.csv
```
