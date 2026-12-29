# P10.6.9 · 按层估计预热成本与 Linux 持续 Decode 验收

在 [P10.6.8](../warmup-int4/README.md) 的 7ab9711 上保留原有策略，新增
`WeightLoading::AsyncCost` 和 `tinyinfer_mpfx_decode --cost`。只影响 CPU 的
MPFQ0004 加载路径，默认仍为 Eager。沿用 SmolLM2-135M-Instruct 和
[G64 中预算混合精度计划](../int4-objective/mix_mid.plan)。

## 窗口如何调整

- 每层首次进入时，由后台线程计量该层所有块的校验耗时，包含校验中发生的缺页，
  排除排队和预取调用。首个获得该组权重的上下文只测量第一块输入的层计算，
  从校验就绪后到 FFN 残差结束。输入嵌入、输出头、后续 chunk、reset 和持续 Decode
  均不重复采样。两个时间均为墙钟时间，可能重叠，不能相加得到 TTFT。
- 分别用首个样本初始化两个指数滑动平均值，之后新样本权重 1/4。目标为
  `clamp(ceil(1.25 × 平滑校验时间 / 平滑计算时间), 2, 6)`。
  两组下限为两名工作线程保留任务，25% 裕量用于吸收抖动。增长直接到目标，
  每次收缩最多一组，已派发的任务继续。以上是实验参数，未针对本轮结果调参。
- 每层完成后按最新估计更新后续窗口。WarmupStats 中 samples、compute_ns、
  check_ns、window_sum 记录已完成样本数、计算和校验累计值及更新后的目标窗口总和。
  最后几层可用任务数受文件剩余组数限制，目标窗口和实际在途数可能不同。

## 方法与判据

CPU 为 i9-13980HX，Ubuntu WSL2，Release 原生指令集。所有对照均在同一可执行文件中
运行旧策略和新策略。文件头、权重、提示词和采样代码相同。

1. 每种策略 104 次独立进程启动，四种策略按四行平衡顺序循环，执行位置和直接前序
   均衡。每次在来宾本地临时副本驱逐文件页缓存，用 mincore 确认 0/51,663 页驻留。
   该方法无法清空宿主和设备缓存。TTFT 从打开模型至 32 token Prefill 后贪心取词，
   含上下文及 16 线程池创建，排除启动进程、分词及准备缓存。峰值为首 token 时的
   进程峰值 RSS，报告各次峰值的中位数。P95、P99 取第 99、103 个有序样本，
   P99 为第二大值，容易受偶发抖动影响。
2. 持续 Decode 选取 P10.6.8 出现差距的全量预取、固定窗口和本次成本窗口。
   分别自由调度及逐线程绑核。每种条件三次新进程，轮换三个模型的映射顺序，
   每个进程复用同一线程池，各上下文先完成预热，再各跑两段不同的 32+256 token。
   第二段反转执行顺序。每种策略每种条件在各映射位置和执行位置各出现两次，
   各计 1,536 步。每轮输出暂存，计时后逐字节比较。时间包含 logits 分配及保留。
   绑核按来宾 thread_siblings_list 每核心选一个逻辑 CPU，调用线程和 15 名工作线程
   各占一核。WSL2 无法保证宿主物理核固定。绑核实验只用于持续 Decode。
3. 每段前后取 getrusage(RUSAGE_SELF) 差值，记录进程 CPU 时间、主次缺页、自愿与
   非自愿上下文切换。进程计数含输出缓冲区和线程池，不能直接当成权重的缺页。
   另将每种加载策略与同计划 MPFQ0003 复制加载参考做 15 篇文本 × 65 位置的
   全量 FP32 logits 比较。两处比较均要求 49,152 维逐字节一致。
4. 本次把相对固定窗口的吞吐下降超过 5% 或单步 P99 上升超过 10% 作为需要复核的
   信号，分别查看自由调度和绑核。阈值用于本次工程判断，无统计显著性含义。

## 冷启动结果

[启动汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/summary.csv) 中时间单位为 ms，各列独立取统计值。

| 策略 | TTFT 中位数 | P95 | P99 | 峰值 RSS MiB | 前台等待中位数 |
|---|---:|---:|---:|---:|---:|
| 全量预取 | 415.89 | 563.00 | 667.47 | 105.81 | 同步校验，未分离 |
| 固定 2 组 | 245.63 | 336.20 | 391.17 | 106.78 | 53.77 |
| 原自适应 | 249.91 | 349.64 | 387.97 | 106.82 | 63.08 |
| 按成本调整 | 232.31 | 376.78 | 432.41 | 106.82 | 52.02 |

相对固定窗口，成本窗口的 TTFT 中位数低 5.4%，P95、P99 分别高 12.1%、10.5%。
104 轮中有 57 轮成本窗口更快，逐轮比值的中位数为 0.975，优势有限。
相对原自适应窗口，TTFT 中位数低 7.0%，P99 高 11.5%。全量预取和固定窗口的
绝对时间与 P10.6.8 记录有明显变化，所有相对比较都使用本轮对照。

成本策略每轮计入 30 层，层计算及校验总时间中位数分别为 140.48 和 173.60 ms。
每轮平均目标窗口的中位数为 2.03，峰值为 2、3、4、6 的轮次分别为 45、56、1、2。
最慢的三轮峰值均为 2，窗口扩大不足以解释尾延迟。完整记录见 [startup.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/startup.csv)。

## 持续 Decode 结果

[分组汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/steady.csv) 中延迟按每 token 的 ms 计。

| 调度 | 策略 | 中位数 | P95 | P99 | token/s |
|---|---|---:|---:|---:|---:|
| 自由 | 全量预取 | 56.96 | 94.40 | 122.61 | 16.46 |
| 自由 | 固定 | 53.79 | 87.65 | 111.36 | 17.55 |
| 自由 | 成本 | 54.27 | 109.22 | 164.11 | 16.07 |
| 绑核 | 全量预取 | 54.10 | 87.17 | 111.38 | 19.56 |
| 绑核 | 固定 | 51.98 | 76.96 | 94.06 | 19.02 |
| 绑核 | 成本 | 52.17 | 77.59 | 93.99 | 20.23 |

成本窗口在自由调度下比固定窗口吞吐低 8.4%、P99 高 47.4%，触发两项复核信号。
绑核时吞吐高 6.3%，P99 基本相同。持续性能尚未全面通过验收，保留 opt-in。

### 回退定位

1. [分段结果](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/blocks.csv) 显示固定窗口相对全量预取的吞吐在自由调度时高
   6.6%，绑核后低 2.7%。模型首轮预热后工作线程退出，非零位置不会再做层校验或
   成本采样。轮换映射后，未复现固定窗口稳定慢于全量预取的现象。
2. 第一进程两个提示词首次运行分别有 226、148 次主缺页，落在全量预取和成本组。
   其他 34 段无主缺页。校验密集层后仍可能触及未使用的词嵌入和新输出页。
   仅作敏感性分析，排除整个首进程后，自由调度三组吞吐分别为 17.49、18.89、
   18.41 token/s，成本组与固定组的差距缩至 2.5%。主表保留全部样本。
   三个自由调度进程的综合吞吐从 14.22 到 21.02，绑核从 15.91 到 32.33。
   进程时段与映射轮次同时变化，不能据此断言某一映射位置或绑核造成差异。
3. [额外派发对照](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/dispatch.csv) 固定在同一个已预热的 AsyncFixed 上下文，
   使用同一份 32+64 输入和相同 Prefill。单线程、原 16 线程池、启用派发采样的
   16 线程池按全部六种排列运行。各组 384 步，吞吐分别为 74.34、48.01、48.19
   token/s。单线程六轮均较快。每 token 有 121 次并行派发，最后一个工作线程
   进入任务的累计延迟平均 14.21 ms，采样组平均单步 20.75 ms。该指标与实际计算
   重叠，不可从单步直接扣除。此项在另一时段单独运行，仅比较内部对照。
4. 这台 WSL2 的短任务并行派发开销值得优先处理。现有数据能确认当前线程配置在
   同上下文中慢于单线程，无法精确追溯历史慢样本，也未测得宿主调度或频率。
   下一步优先测按投影选择更小线程组，独立控制嵌入预热和输出缓冲区分配。

## 一致性

416 次首 token 全为 284。四策略各 [975 个参考位置](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/logits.csv) 的 logits
均与复制路径逐字节一致。两种调度下的 [9,216 步记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cost-int4/linux/decode.csv) 每段与
同进程同输入的首个策略比较，额外派发对照的 1,152 步也与同一参考一致。

## 复现

按 P10.6.8 的导出流程生成两个模型，重新构建 tinyinfer_checkpoint_bench、
tinyinfer_mpfx_decoder_tests 和 tinyinfer_mpfx_decode。Linux 测量需要 16 个可用核心、
可读取的 /proc 和 /sys 拓扑以及允许线程设置亲和性。只传已有结果目录可离线重算。

```bash
python3 -B benchmarks/int4_cost.py build-linux-p1066/results69 \
  --bench build-linux-p1066/benchmarks/tinyinfer_checkpoint_bench \
  --reference build-decode-native/mix-mid-v3.mpfq --model build-decode-native/mix-mid-v4.mpfq
python3 -B benchmarks/int4_cost.py docs/benchmarks/cost-int4/linux
python3 -B -m unittest discover -s benchmarks -p 'test_int4*.py'
```
