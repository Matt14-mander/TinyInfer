# P10.7.1 · 混合 INT4 投影的线程扫描与并行收益

从 [P10.6.9](../cost-int4/README.md) 的 b7dab8c 开始。i9-13980HX，Windows MSVC
及 Ubuntu WSL2 GCC 原生指令 Release 构建。实测 SmolLM2-135M-Instruct
[中预算 G64](../int4-objective/mix_mid.plan) 的 MPFQ0004，AsyncFixed，16 线程
Hybrid 池，自适应自旋上限 40 μs，自由调度。保留模型默认调度，本阶段只做离线选择。

## 测量口径

- 使用 [冻结输入](../int4-objective/samples.txt) 第一篇的 32 token Prefill 与 8 步
  teacher-forced Decode。每轮请求 1、2、4、6、8、9、12、16 线程，含调用者。
  共 8 轮，循环换位让每个请求在各执行位置出现一次。各组合重复两遍，交替先后，
  分别测投影时间和线程派发。每个请求每遍共 64 步，四个层内组各 1,920 次调用，
  LM Head 64 次。所有层都实际执行，未循环重放单个矩阵。
- 计时从量化激活准备好后至投影返回，含任务派发、计算和同步。QKV 和 Gate/Up
  使用联合调度。另一次记录任务发布前至最后一名工作线程进入任务的时间。
  单线程不派发，记为 0。派发与有用计算重叠，两列来自不同遍次，不能直接相减。
  线程池轨迹有长度上限，校验每步的 121 个并行事件和实际线程数。
- 每个 64 列分块独立分配，联合调度受最大单矩阵分块数限制。
  QKV、O、Down 最多使用 9 线程。Gate/Up 上限 24，Head 上限 768，均再受池大小限制。
  所有带宽按实际打包权重与缩放系数字节数除以投影时间，单位十进制 GB/s。
  这是有效权重带宽，不代表硬件 DRAM 流量。五组每 token 合计 98,205,696 字节，
  不含嵌入、归一化和 KV。当前混合计划会恢复部分层到 INT8，LM Head 为 INT8。
- [Linux 全扫描](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/linux/projections.csv) / [Windows 全扫描](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/windows/projections.csv)
  保留每个请求的实际参与数、时间、派发、带宽和相对单线程加速比。各轮先取
  每调用或每 token 平均再取轮间中位数。原始记录在相应目录的 scan.csv。

## 离线成本模型

对投影组 g、实际线程数 n，以每 token 总投影耗时构造经验成本 T(g,n)。
同轮中重复命中分块上限的请求先取中位数，再取八轮中位数。收益为 T(g,1)/T(g,n)。
选取成本不超过最低成本 1.03 倍的最小线程数，3% 是减少近似平局时线程消耗的经验值。
组合成本估计为五项之和，忽略组间线程唤醒历史和非投影阶段，须独立端到端验证。

| 平台 | QKV | O | Gate/Up | Down | LM Head | 原配置投影和 → 选择后 ms/token |
|---|---:|---:|---:|---:|---:|---:|
| [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/linux/teams.csv) | 1 | 1 | 1 | 1 | 16 | 21.95 → 7.99 |
| [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/windows/teams.csv) | 2 | 1 | 2 | 2 | 16 | 8.03 → 5.01 |

下表以每次投影为单位，时间和最后工作线程进入延迟均为 μs。带宽为 GB/s。

| 投影 | Linux 时间 | 派发 | 带宽 | Windows 时间 | 派发 | 带宽 |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 40.65 | 0 | 10.51 | 24.31 | 2.44 | 17.57 |
| O | 19.18 | 0 | 10.59 | 15.51 | 0 | 13.11 |
| Gate/Up | 99.73 | 0 | 10.57 | 55.31 | 0.95 | 19.06 |
| Down | 56.07 | 0 | 10.45 | 32.56 | 2.79 | 18.00 |
| LM Head | 1517.58 | 383.90 | 19.82 | 1179.76 | 73.88 | 25.50 |

Linux 六线程 O 的派发为 123.70 μs，单线程整次投影仅 19.18 μs。Gate/Up
双线程 99.02 μs 与单线程 99.73 μs 接近，模型选择单线程。Head 单次有
30,081,024 字节，Linux 和 Windows 的 16 线程分别比单线程快 1.97 倍和 1.75 倍。

## 独立文本验证

后六篇各用 32 token Prefill 和 64 步 Decode。每篇对照三种方案并轮换全部六种
执行顺序。原配置为 6/6/9/9/16，单线程和选择方案均保持联合投影，池大小不变。
只计 Decode，包含独立 logits 分配，计时后再比较。每个方案 384 步，
吞吐为总步数除以总时间，P95、P99 取第 365、381 个有序样本。尾部样本有限。

| 平台 | 配置 | 中位 ms | P95 ms | P99 ms | token/s |
|---|---|---:|---:|---:|---:|
| [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/linux/summary.csv) | 原配置 | 26.57 | 35.08 | 40.14 | 37.15 |
| Linux | 单线程 | 10.94 | 16.59 | 22.36 | 84.99 |
| Linux | 选择方案 | 9.77 | 13.04 | 19.93 | 98.45 |
| [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/windows/summary.csv) | 原配置 | 29.46 | 72.30 | 105.11 | 28.81 |
| Windows | 单线程 | 36.01 | 71.99 | 136.09 | 25.19 |
| Windows | 选择方案 | 23.11 | 58.75 | 109.84 | 35.22 |
| [Windows 复测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scaling/windows/repeat_summary.csv) | 原配置 | 29.92 | 58.23 | 79.58 | 30.18 |
| Windows 复测 | 单线程 | 37.96 | 60.67 | 96.62 | 25.48 |
| Windows 复测 | 选择方案 | 20.39 | 48.92 | 64.76 | 40.64 |

Linux 选择方案较原配置吞吐为 2.65 倍，比全单线程快 15.8%。每 token 并行派发
从 121 次降至 1 次。Windows 降至 91 次，首次较原配置快 22.3%，六篇中五篇更快。
固定同一方案重新启动进程复测后快 34.7%，六篇均更快。Windows 首次 P99 升高
4.5%，复测下降 18.6%，不能认定尾延迟稳定改善。没有固定宿主频率或隔离背景负载，
尤其 Windows 的扫描和独立验证耗时差距很大，投影和只适合比较候选配置。
WSL2 来宾与 Windows 宿主调度不同，不建议跨环境直接套用选出的线程数。

所有配置先与同模型显式单线程、关闭联合投影的参考比较 Prefill 末尾 logits，
然后对每步全部 49,152 个 FP32 值做逐字节比较，发现差异立即中止。
每平台扫描 1,024 步、每轮独立验证 1,152 步，含 Windows 复测共 5,504 个
Decode 位置通过。该对照验证线程和联合调度保持结果一致，不评估相对 FP32 模型的量化误差。

## 复现

使用 P10.6.9 的同一模型。DecodeProfile 和线程池接口有更新，须重新编译库和调用方。

```bash
cmake --build build-linux-p1066 --target tinyinfer_int4_scaling
python3 -B benchmarks/int4_scaling.py build-linux-p1066/results71 \
  --bench build-linux-p1066/benchmarks/tinyinfer_int4_scaling --model build-decode-native/mix-mid-v4.mpfq
python3 -B benchmarks/int4_scaling.py docs/benchmarks/int4-scaling/linux
python3 -B benchmarks/int4_scaling.py docs/benchmarks/int4-scaling/windows --repeat
python3 -B -m unittest discover -s benchmarks -p 'test_int4*.py'
```

Windows 使用对应的原生构建目录和 exe。传入模型与基准并加 --repeat 可冻结选择
再跑独立验证。只给结果目录时离线回放，不需要模型。
