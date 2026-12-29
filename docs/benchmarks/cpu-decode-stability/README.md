# P11.6.6 · CPU Decode 稳定性与持续到达验收

Windows，i9-13980HX，MSVC Release，进程亲和性 0x55，四线程，SmolLM2-135M-Instruct
W8A8、Paged KV。模型 SHA-256、Worker 摘要、输入及 Dense 参考输出见
[原始请求记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-stability/arrivals.jsonl.gz)首行。计时分三组独立执行。未修改生产调度策略。

## 长提示 B=8

[原始基准](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decoder-ops/long.csv)和[六轮复测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-stability/workers.csv)均使用 256 Token 提示、
首 Token 后 40 步，缓存关闭。两版常驻 Worker 交替顺序，逐请求核对生成结果。
每版先预热，复测只跑 B=8，原始基准还穿插 B=1、4。下表为含 Python 与 Worker 通信的
单步延迟，单位 ms。合并所有步按最近秩取分位数，最后一列为各轮平均步耗时的中位数。

| 测量 | 版本 | 步数 | P50 | P95 | P99 | 最大 | TPOT |
|---|---|---:|---:|---:|---:|---:|---:|
| 原始 | P11.6.4 |120|37.10|44.37|49.46|54.53|37.82|
| 原始 | P11.6.5 |120|30.29|62.92|89.00|117.35|29.98|
| 复测 | P11.6.4 |240|37.54|55.36|61.74|76.73|38.74|
| 复测 | P11.6.5 |240|34.11|61.97|79.27|83.00|35.32|

**尾延迟回退复现，稳定性仍未达标。** 新版复测 13 个达到或超过 P95 的步全部来自第 5 轮
（trial=4），分布在第 5 到 36 步（从 0 开始）。这轮新版首 Token 也用了 10.44 s，
其余轮为 5.56–7.72 s，慢段在 Decode 前已经出现。旧版同轮平均步耗时也最高。
仅做敏感性检查时，双方一起去掉这轮，P95/P99 为 53.28/59.99 和 47.45/51.54 ms。
主表保留所有轮次。单轮异常足以翻转结论，不宜按单次 P99 决定是否回滚算子。

### 同一步的 CPU、派发和算子

[原生跟踪](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-stability/trace.csv)另跑两种等待策略各 6 轮，交替先后，所有输出相同。只测 Engine.step，
不含外层事件读取、计数器采集与 CSV 输出。内部埋点有开销。480 步均为 8 行、121 次
并行派发，无回退，Q/K/V/O/Up/Gate/Down/Head 线程选择固定为 4/4/4/1/4/4/3/4。
[汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-stability/tail.json)按各策略 P95 划分慢步。每组 227 个普通步、13 个慢步，下表为均值。

| 等待 | 分组 | 步 ms | 估计 MHz | 派发累计 ms | 单次最大 ms | Attention ms | 五组投影 ms | 其余算子 ms | 未覆盖 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 阻塞 | 普通 |30.60|3220|4.84|0.49|14.45|12.69|2.89|0.57|
| 阻塞 | 慢 |50.92|2874|13.42|1.57|24.40|20.96|4.80|0.75|
| 自旋 40 µs | 普通 |35.15|3018|4.98|0.51|16.57|14.64|3.29|0.65|
| 自旋 40 µs | 慢 |63.76|2477|16.19|1.48|30.51|26.90|5.23|1.13|

- 阻塞时慢步增量约 20.32 ms，Attention 和投影解释其中约 90%。其余算子包括嵌入、
  Norm、残差、RoPE、激活和校验。量化已计入投影。CSV 的算子列单位为 ns。
- 派发延迟是提交到最后一个参与线程进入的间隔，包括唤醒、排队和抢占等因素。
  同步等待与计算可能重叠，不能把派发累计再加到算子墙钟时间上。
  阻塞时步耗时与派发累计、估计频率的 Pearson 相关分别为 +0.86、−0.56，
  分轮去均值后为 +0.83、−0.51。降低频率和派发变慢可能有共同原因。
- Windows 使用 PDH 的未封顶 Processor Performance 百分比乘各核心名义 MHz，
  取进程掩码内平均值，480 步均有四核样本。它近似反映该时段核心运行频率，
  包含其他进程的影响。非 Windows 或计数器不可用时留空。进程 CPU 时间粒度较粗。
- 阻塞和固定自旋的 P95/P99 分别为 46.44/56.14 和 56.03/72.40 ms。
  自旋的每步最大派发延迟 P99 从 2.44 降至 2.00 ms，整体尾延迟却更差。
  继续默认阻塞。无埋点的复测没有同步频率数据，不能将第 5 轮直接归因于热降频或某个算子。
  下一步应让两版在固定功耗条件下同时具备相同埋点，记录上下文切换和功耗限制事件。

## 持续到达

四段不同的真实文本各取 32 Token，循环请求，每次生成 8 Token。Engine 上限 B=8，
每步预算 256 Token，分块 32，16 Token/页，128 页，开启缓存时容量 48 页。
两进程常驻并先预热。关闭模式无缓存，冷模式每轮从空缓存开始并允许填充，热模式计时前
先跑四个提示。平均每请求复用 0、29.06、31 Token，最后一枚提示 Token 重新计算。
每速率两轮，每轮 64 请求，三种模式共用相同的抖动到达时间和顺序，测量次序打乱。
1,536 个请求的 12,288 个输出 Token 均与串行 Dense 一致。无批量回退，清缓存后无残留 KV。

下表时延单位 ms。TTFT 从计划到达起算，包含控制器延迟和排队。TPOT 为每请求后七个
Token 间隔的均值。ITL 合并所有单个间隔。分位数合并两轮 128 个请求计算。
全程吞吐包含排空，单位为输出 Token/s。[全部分位数及两轮范围](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decode-stability/arrivals.jsonl.summary.json)。

| 请求/s | 缓存 | TTFT P50/P95/P99 | TPOT P50/P95/P99 | ITL P99 | 请求总延迟 P99 | 全程吞吐 |
|---:|---|---|---|---:|---:|---:|
|6|关闭|65.8/177.0/309.8|12.7/72.7/107.2|172.4|912.9|47.9|
|6|冷|9.7/47.1/59.4|9.2/11.6/14.7|16.8|182.5|48.2|
|6|热|10.3/22.0/29.1|9.5/15.0/18.6|19.9|151.0|48.2|
|24|关闭|909.4/2523.8/2632.6|60.7/90.1/99.7|257.1|2953.7|112.5|
|24|冷|32.5/108.0/181.7|18.5/27.4/41.4|55.5|389.0|185.9|
|24|热|29.8/151.5/227.5|18.6/49.8/50.5|73.6|513.6|175.9|
|64|关闭|1605.6/3099.0/3289.2|47.2/65.8/71.0|253.2|3463.1|121.5|
|64|冷|480.1/840.8/870.5|22.6/27.6/40.9|65.7|1047.0|275.3|
|64|热|348.7/603.2/632.7|24.6/27.7/29.1|43.9|778.1|297.2|
|128|关闭|1992.6/3939.6/3976.9|27.8/68.1/74.0|324.8|4087.1|117.9|
|128|冷|702.9/1302.4/1339.7|17.8/25.5/39.3|70.3|1445.0|292.9|
|128|热|528.1/1126.1/1162.7|22.8/28.1/31.0|55.5|1283.6|311.9|

饱和吞吐取完成时间排序中间 60% 窗口内的交付速率，要求至少 90% 时间有超过 8 个
已到达且未完成的请求（含等待提交），取最高两个合格速率的中位数。64 和 128 请求/s
均全程覆盖该窗口。关闭、冷、热分别为 **121.7、323.2、322.6 Token/s**。高压时窗口可延伸到
排空阶段，不能据此保证长期无积压。128 请求/s 下前四请求 TTFT 中位数为 362.8、211.8、
26.9 ms。冷缓存很快趋近热缓存，预热主要改善首次访问。24 请求/s 下热缓存尾延迟更高，
两轮小样本不足以证明预热总能改善尾部。四个重复提示代表高复用负载，不能外推到唯一提示。

## 复现

使用 Python 3.10+，打开 TINYINFER_BUILD_BENCHMARKS，先分别保存 6d377c4
和 1b41c17 对应的 Release Worker。亲和性掩码须适配主机。分别运行，避免竞争。
Windows 完整 CTest 64/64，WSL Ubuntu 22.04 相关 CTest 9/9，Python 39/39。
两平台各 270 行 Dense、270 行 Paged 的 49,152 维 logits 均与各自串行结果逐位一致。

```powershell
cmake --build build-decode-native --target miniprefix_decode_stability miniprefix_quantized_compare
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1164-worker.exe build-decode-native/p1165-worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-decode-native/replay66.csv --weight-bytes 142884864 --reference-name P11.6.4 --worker-name P11.6.5 --trials 6 --steps 40 --prompt 256 --sizes 8
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_decode_stability.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','6'],stdout=open('build-decode-native/trace66.csv','w')); pin(p,0x55);exit(p.wait())"
python -m miniprefix.benchmarks.decode_tail build-decode-native/trace66.csv build-decode-native/replay66.csv
python -m miniprefix.benchmarks.cpu_sustained build-decode-native/p1165-worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-decode-native/arr66.jsonl.gz --rates 128 64 24 6
build-decode-native/miniprefix/miniprefix_quantized_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt sweep
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
```
