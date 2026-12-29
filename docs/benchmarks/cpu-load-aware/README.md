# P11.6.7 · CPU 负载感知调度

默认仍为阻塞等待。以环境变量 `MINIPREFIX_CPU_POLICY=adaptive` 启用 W8A8 Worker 的新策略，
设为 `blocking` 或取消变量即可恢复。策略在进程启动时确定。适用于 Dense 和 Paged KV。

## 决策与测量

- 线程池对每次并行派发中最后一名工作线程的进入延迟做指数平滑，新样本占 1/8，
  上限 200 µs。平滑值达到 60 µs 时暂停自旋，回落至 30 µs 时恢复。
  正常时按历史等待、任务间隔和团队规模调整，预算上限 8 µs。派发延迟会和实际计算重叠。
- Decode Attention 根据查询头数乘所有行可见长度决定参与线程数。
  通常每 512 个头与 Token 的组合允许一个线程，高延迟时提高到 1024，至少一个，
  仍受原有上限约束。至少一行可见长度达到 256 且平均每线程至少四个头时，
  空闲线程原子领取下一个完整查询头。每个头的归约顺序保持不变，线程使用独立分数缓冲。
  其余情况保留静态分配。矩阵投影继续使用已有 ProjectionScheduler。
- 上述阈值是本轮试验设置。只用线程池内的轻量计时做在线决策。频率、迁移、
  系统上下文切换与性能限制计数仅在诊断版开启。

## 长提示回放

Windows、i9-13980HX、MSVC Release、四线程、掩码 0x55。真实 SmolLM2-135M-Instruct，
W8A8 Paged KV，关闭缓存。P11.6.6 为提交 3bfd473 的 Worker。两版常驻，先预热，
六轮交替先后，每轮 B=8、输入 256 Token、首 Token 后连续 40 步。
[原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/workers.csv)保留全部轮次。每版合并 240 步按最近秩计算分位数。
TPOT、吞吐和 CPU 时间分别取六轮中位数。CPU 时间以 Decode 前后的 Worker 进程内核态
和用户态时间差除以 40，含多线程累计，排除 Prefill，Windows 计时粒度较粗。

| 策略 | TPOT ms | P50 ms | P95 ms | P99 ms | 最大 ms | CPU ms/步 | Token/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| P11.6.6 阻塞 |39.96|36.24|61.73|68.76|71.77|85.94|201.92|
| P11.6.7 自适应 |33.12|32.51|44.41|51.47|52.68|84.96|241.66|

每轮 TPOT（ms）分别为 36.27、32.84、43.66、47.67、44.24、30.07 和
36.46、33.72、36.50、32.50、32.51、31.95。新版在第 3 至 5 轮改善，其余三轮略慢。
P95/P99 分别下降 28.1% 和 25.2%。该样本的主要收益来自减少慢轮，仍有明显的运行间波动。

## 原生诊断

[逐步记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/trace.csv)与[统计结果](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/tail.json)来自独立的四轮交替诊断，每种策略 160 步。
Engine.step 内开启阶段计时和派发跟踪，外部读取 PDH。由于采集会改变相邻步之间的间隔，
此表用于辅助分析，性能验收采用上方无埋点 Worker 数据。

| 每步均值 | 阻塞 | 自适应 |
|---|---:|---:|
| 进程上下文切换次数 |516.79|389.01|
| 线程进入任务时观察到的逻辑 CPU 变化次数 |246.29|232.00|
| 派发延迟累计 ms |7.35|6.60|
| Attention ms |16.20|14.63|
| 矩阵投影 ms |14.39|13.56|
| 进程 CPU ms |72.56|76.66|
| 估计 MHz |3549|3600|
| 工作线程分配的自旋预算合计 µs |0|119.12|

两种策略的原生 P95/P99 分别为 47.14/53.66 和 43.24/46.33 ms。
每步 121 次并行派发，454 个参与线程位置样本。迁移按同一线程相邻任务入口的逻辑
CPU 变化计数，无法观察两次采样间往返迁移。预算为所有工作线程分配量，实际自旋可能提前结束。
原生诊断中 CPU 时间均值升高，结合无埋点对照的小幅下降，无法断言存在稳定 CPU 节省。

Windows 按 PID 核对主线程和两组各三个常驻工作线程的 PDH 原始上下文切换计数，
取步前后之差，边界包含少量采样活动。Linux 读取 /proc/self/task 各线程主动与非主动切换。
Windows 取亲和性掩码内各核心的最低 Performance Limit 和限制标志按位或，320 步均为
100% 和 0。没有检测到系统报告的性能限制。该信号无法排除瞬时热降频或硬件 PL1/PL2 限制，
也不测量实际瓦数。无可用计数器时相应列留空。四核频率沿用 P11.6.6 的估计口径。

## 持续到达

沿用 [P11.6.6 的口径](../cpu-decode-stability/README.md)。两个版本在相同的速率、
缓存状态和轮次下使用相同请求，交替执行。每版 3 个速率 × 3 种缓存状态 × 2 轮 × 64 请求，
四个真实提示各取 32 Token，生成 8 Token。冷缓存从空开始并允许复用，热缓存提前填充。
每版 1,152 请求共 9,216 个输出 Token。逐条校验请求顺序、计划到达时间、生成 Token、
缓存计数及排空后的 KV 释放。两版均无批量回退。

| 前缀缓存 | 阻塞饱和吞吐 | 自适应饱和吞吐 | 变化 |
|---|---:|---:|---:|
| 关闭 |107.76|104.69|−2.8%|
| 冷 |281.71|284.99|+1.2%|
| 热 |285.39|285.61|+0.1%|

单位为输出 Token/s。每轮取请求完成时间中间 60% 的交付速率，按速率取两轮中位数，
对积压覆盖至少 90% 的最高两个速率（64、128 请求/s）再取中位数。窗口可以延伸至排空期。
对照使用本轮同机测得的 P11.6.6 数据，以降低不同日期处理器状态的影响。

下表为全程吞吐与请求时延，每格依次列出阻塞 / 自适应。全程吞吐包含排空。

|请求/s|缓存|Token/s|TTFT P95 ms|TPOT P95 ms|请求 P99 ms|
|---:|---|---:|---:|---:|---:|
|24|关闭|102.2 / 97.7|2178 / 2450|78.8 / 86.2|2755 / 2868|
|24|冷|184.8 / 184.2|134 / 140|32.3 / 33.4|407 / 414|
|24|热|183.4 / 185.0|51 / 54|26.9 / 26.1|239 / 229|
|64|关闭|106.6 / 98.8|3672 / 4323|77.0 / 85.0|3946 / 4779|
|64|冷|252.0 / 261.3|972 / 876|30.3 / 28.2|1177 / 1065|
|64|热|275.0 / 265.0|787 / 881|31.2 / 35.7|962 / 1079|
|128|关闭|103.8 / 109.5|4582 / 4203|73.9 / 72.9|4765 / 4377|
|128|冷|247.7 / 250.9|1454 / 1439|31.0 / 29.1|1619 / 1614|
|128|热|271.9 / 279.5|1262 / 1210|30.9 / 31.1|1439 / 1392|

短提示的持续负载没有稳定提速。尤其 64 请求/s 关闭缓存时，请求 P99 增加约 21%。
因此保留默认阻塞，仅建议针对长提示批次评估可选策略。归档包含
[阻塞原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/block.jsonl.gz)、[自适应原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/adaptive.jsonl.gz)、
[阻塞汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/block.jsonl.summary.json)和[自适应汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-load-aware/adaptive.jsonl.summary.json)。

## 数值与回归

Windows CTest 64/64，WSL Ubuntu 22.04 核心 CTest 9/9，Python 42/42。
两平台各通过 860 行、每行 49,152 维 FP32 logits 的逐位对照。短上下文保留原来的
96 Token 上限，Dense、Paged 各 270 行，含部分页共享、COW 和变批量。长上下文单独加载
296 Token 配置，B=8 连续 40 步，共 320 行，对比自适应 Paged 批量与阻塞 Dense 逐请求计算。
合成回归另覆盖八请求共享 255 Token 部分页前缀后分叉、跨页追加、线程池异常及压力恢复。

## 复现

Python 3.10+，开启 TINYINFER_BUILD_BENCHMARKS。在更新前保存旧 Worker，
使用相同编译选项。依据机器修改亲和性掩码。各测试单独运行，保证没有并发编译。

```powershell
cmake --build build-decode-native --target miniprefix_worker miniprefix_decode_stability miniprefix_quantized_compare
$env:MINIPREFIX_CPU_POLICY='adaptive'
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1166-worker.exe build-decode-native/miniprefix/miniprefix_worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-decode-native/replay67.csv --weight-bytes 142884864 --reference-name P11.6.6 --worker-name P11.6.7 --trials 6 --steps 40 --prompt 256 --sizes 8
python -m miniprefix.benchmarks.cpu_sustained build-decode-native/miniprefix/miniprefix_worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-decode-native/adaptive67.jsonl.gz --rates 128 64 24 --reference build-decode-native/p1166-worker.exe build-decode-native/block67.jsonl.gz
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_decode_stability.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','4','adaptive'],stdout=open('build-decode-native/trace67.csv','w')); pin(p,0x55);exit(p.wait())"
python -m miniprefix.benchmarks.decode_tail build-decode-native/trace67.csv build-decode-native/replay67.csv
build-decode-native/miniprefix/miniprefix_quantized_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt adaptive
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
```
