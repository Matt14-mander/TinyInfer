# P10.6.8 · 异步模型预热

沿用 [P10.6.7](../prefetch-int4/README.md)（796370e）的 MPFQ0004 和
[SmolLM2-135M-Instruct G64 中预算方案](../int4-objective/mix_mid.plan)。
CPU 解码器默认仍在打开时完整校验。以下策略需要显式启用，文件在映射期间须保持不变。

| CLI | WeightLoading | 行为 |
|---|---|---|
| --prefetch | Prefetch | 打开时提示预取全部密集权重，首次使用时由计算线程校验 |
| --async | AsyncFixed | 两个后台线程，固定提前准备两组 |
| --adaptive | AsyncAdaptive | 同样两个后台线程，根据计算线程等待情况调整窗口 |

## 执行与失败语义

打开时同步检查元数据、文件长度和校验表。异步模式随后启动计划级工作线程，
按计算顺序处理 30 层，最后一组包含最终归一化与输出头。每组先派发系统预取提示，
再派发校验，两个任务可并行。Windows 使用 PrefetchVirtualMemory，Linux 使用
madvise(MADV_WILLNEED)。提示成功不保证页面驻留。计算线程只在需要某组时等待
它的两项操作成功，可以同时计算前面的层。输入嵌入继续按需检查每 32 行的块。

窗口初始为 2。计算到达时若该组尚未就绪，下一窗口增 1，上限 6。
连续 3 次就绪则减 1，下限 1。最后一组无需更新窗口。只有领先的上下文推进窗口，
其他上下文和 reset 复用校验结果。后台失败会唤醒等待者并保留异常，该计划后续
使用仍会报错。失败的追加不会提交上下文长度。放弃未用计划时会唤醒并回收线程，
等待正在执行的任务退出后再释放映射。全部任务派发并完成后线程退出。

```cpp
using namespace tinyinfer::cpu;
auto model = map_segmented_mpfx("mix-mid-v4.mpfq", 288, WeightLoading::AsyncFixed);
auto ctx = model.plan.create_context();
auto logits = ctx.prefill({1, 123, 567});
auto stats = model.plan.warmup_stats();
```

## 方法

- 同机 i9-13980HX，Release 构建。Linux 使用 WSL2 来宾本地临时副本，每次独立进程前
  以 POSIX_FADV_DONTNEED 驱逐并用 mincore 确认驻留 0/51,663 页。宿主和存储设备
  仍可能有缓存。Windows 每轮先完整顺序读文件，只衡量文件预读后的新进程启动。
- 三策略的 6 种顺序各重复 17 次，每策略 102 个新进程。TTFT 从打开模型到贪心
  选出首 token，包含构建上下文、16 线程池和 32 token Prefill，排除进程创建、
  分词与准备缓存。峰值取各进程截至首 token 的峰值 RSS 或工作集中位数。
  P95、P99 取排序后第 97、101 个观测值，P99 对个别系统抖动敏感。
- 持续 Decode 在另一个进程内使用三个已预热上下文，按 6 种顺序轮换，每轮重置后
  用同一段 32 token 输入再连续解码 256 个给定 token。输入来自顺序拼接的
  [冻结语料](../int4-objective/samples.txt)。16 线程共享池，投影线程数
  6/1/1/6/9/9/9/16，启用联合调度。计时含 logits 分配和保留，排除 Prefill、
  日志输出与逐字节比对。各策略合计 1,536 步，吞吐按总步数除以总耗时。
- 除连续解码三方逐步比对外，每种策略还和同计划的 MPFQ0003 复制加载路径对照。
  15 篇文本分别比较一次 Prefill 末尾和 64 次 Decode 的全部 49,152 维 FP32 logits。
  两种比对均使用 memcmp，出现不一致即停止。

## 结果

首 token 延迟，单位 ms。各列独立取统计值。峰值单位 MiB。

| 环境 | 策略 | 加载中位 | TTFT 中位 | P95 | P99 | 峰值中位 | 峰值最大 |
|---|---|---:|---:|---:|---:|---:|---:|
| Linux 冷 | 全量预取 | 25.88 | 551.43 | 900.65 | 1489.49 | 105.94 | 110.82 |
| Linux 冷 | 固定 | 11.38 | 327.65 | 561.31 | 616.59 | 106.80 | 110.68 |
| Linux 冷 | 自适应 | 11.46 | 342.71 | 599.81 | 712.12 | 106.81 | 111.03 |
| Windows 预读 | 全量预取 | 7.38 | 226.59 | 256.80 | 274.74 | 106.36 | 106.43 |
| Windows 预读 | 固定 | 0.36 | 120.45 | 135.25 | 139.90 | 106.39 | 106.46 |
| Windows 预读 | 自适应 | 0.37 | 125.91 | 140.38 | 148.43 | 106.39 | 106.45 |

Linux 固定窗口在 102 轮中有 101 轮快于全量预取，TTFT 中位数下降 40.6%，
P95 下降 37.7%，P99 下降 58.6%。每轮都校验完 31 组。固定窗口等待次数和
累计等待时间的中位数为 2 次、62.28 ms，自适应为 7 次、81.59 ms。
自适应在 42 轮中快于固定，实际窗口覆盖 1–6。Windows 两者分别等待 4 次、
43.01 ms 和 7 次、48.04 ms。等待只统计前台阻塞，不能视为纯 I/O 耗时。
Linux 主缺页中位数从 77 增至 107 和 105。预热收益与计算及校验并行相符，
本实验没有隔离预取、并行校验各自的贡献。对本模型优先试用固定窗口。

持续 Decode 的单步延迟，单位 ms。吞吐单位 token/s。

| 环境 | 策略 | 中位 | P95 | P99 | 吞吐 |
|---|---|---:|---:|---:|---:|
| Linux | 全量预取 | 28.38 | 44.58 | 58.40 | 33.38 |
| Linux | 固定 | 29.97 | 66.56 | 79.49 | 29.09 |
| Linux | 自适应 | 28.41 | 49.46 | 61.84 | 32.42 |
| Windows | 全量预取 | 11.87 | 16.04 | 18.70 | 83.17 |
| Windows | 固定 | 11.70 | 15.21 | 16.49 | 85.05 |
| Windows | 自适应 | 11.45 | 17.33 | 19.28 | 83.52 |

Linux 首轮固定窗口的首段只有 16.99 token/s，故另用同一来宾本地模型副本
启动两个独立进程，分别执行一次 `tinyinfer_checkpoint_bench continuous 模型 samples.txt`。
保持相同的 6 种顺序和逐步 logits 校验。以下结果保留首轮，未剔除慢样本。
[分轮吞吐与尾延迟](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/warmup-int4/linux/recheck.csv) 中 run 0 为上表数据。

| Linux 吞吐 | 全量预取 | 固定 | 自适应 | 固定相对全量 |
|---|---:|---:|---:|---:|
| 首轮 | 33.38 | 29.09 | 32.42 | −12.8% |
| 复测 1 | 45.91 | 43.65 | 45.90 | −4.9% |
| 复测 2 | 43.10 | 42.77 | 42.54 | −0.8% |

固定窗口在 Linux 三轮中吞吐都偏低，幅度不稳定。首轮的 P99 差距也从
21.09 ms 缩小到 9.08、1.09 ms。预热工作在持续 Decode 前已结束，实验未隔离
虚拟机调度、映射顺序和 CPU 频率的影响，无法将差距归因到某一因素。
对持续吞吐敏感时应在目标机器复核，暂不更改默认加载策略。

两平台所有启动的首 token 均为 284。每平台每策略与复制参考的 975 个位置
以及三策略连续解码的 1,536 个位置均逐字节一致。原始数据与汇总见
[Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/warmup-int4/linux/summary.csv) 和 [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/warmup-int4/windows/summary.csv) 同目录下的 CSV。

## 复现

沿用 [P10.6.7 导出步骤](../prefetch-int4/README.md#使用与复现)，重新构建
tinyinfer_checkpoint_bench、tinyinfer_mpfx_decode 和 tinyinfer_mpfx_decoder_tests。
内部 CheckedBlocks 布局发生变化。若 MSVC 增量构建未跟踪头文件依赖，
请清洁重建，确保 mapped_file.cpp 和 packed_checkpoint.cpp 使用同一布局。
在对应平台使用其原生 Python 运行，Windows 下更换构建目录和可执行文件后缀。

```bash
python3 -B benchmarks/int4_warmup.py build-linux-p1066/results68 \
  --bench build-linux-p1066/benchmarks/tinyinfer_checkpoint_bench \
  --reference build-decode-native/mix-mid-v3.mpfq --model build-decode-native/mix-mid-v4.mpfq
python3 -B benchmarks/int4_warmup.py docs/benchmarks/warmup-int4/linux
python3 -B -m unittest discover -s benchmarks -p 'test_int4*.py'
```

只传结果目录会检查原始记录并重算 summary.csv，无需模型。
