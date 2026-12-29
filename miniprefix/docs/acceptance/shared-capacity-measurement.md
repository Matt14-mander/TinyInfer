# 共享容量准入：测量与压力验收（2026-11-23）

基于共享感知准入提交 `a3cb172`，本次新增测量工具及只读账本接口，修正压力测试包装层遗漏三参数准入转发的问题。生产准入、调度、缓存及 CUDA kernel 语义未改。

## 测量协议

RTX 4070 Laptop 8 GiB，CUDA 12.5.1，MSVC 14.29 Release，SmolLM2-135M-Instruct FP32。使用同一二进制切换保守/共享策略。合法合成 token prompt 长度 65/68/71/74，共享前 64 token，输出各 8 token；batch=4，token budget=32，chunk=16，页长=8。

所有输出逐 token 对照同后端无缓存参考。计时从计划到达开始，包含引擎内排队和同步 step 造成的提交延迟，排除加载、参考、预热及 prime；不包含 tokenizer、IPC/HTTP。主机观测及正确性检查在计时区间内。策略、缓存、速率和诊断池大小按轮打乱。没有锁频或隔离桌面，不进行显著性推断。

下表为三轮指标的中位数；分位数先按轮求，再取中位数，不是合并样本分位数。吞吐为输出 token/s，延迟为 ms。完整协议见 [测量说明](../shared_capacity_measurement.md)。

## 持续到达扫描

20 页物理池，每个配置 3 × 64 请求，off/cold/hot 分别表示关闭缓存、空缓存在线学习和预热缓存。54 个案例全部通过，合计 3,456 个请求；清理后预约、KV、页表均归零。高到达率的到达窗口较短，使用下文长窗口诊断复核，不能仅凭短窗口吞吐称为持续饱和上限。

| 请求/s | 缓存 | 准入 | TTFT p50/p99 | TPOT p50/p99 | E2E p99 | 服务窗口 tok/s | 到达窗口 tok/s / 积压 | 平均/峰值 active | 容量等待 p95 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | cold | conservative | 17.1/60.5 | 8.0/16.8 | 143.5 | 80.2 | 80.3 / 0% | 0.70/2 | 0.0 |
| 10 | cold | shared | 18.8/132.7 | 9.7/71.2 | 566.1 | 80.7 | 79.8 / 0% | 1.05/4 | 0.0 |
| 10 | hot | conservative | 17.4/33.3 | 6.9/10.8 | 97.2 | 80.3 | 80.3 / 0% | 0.59/2 | 0.0 |
| 10 | hot | shared | 17.4/49.9 | 6.7/29.3 | 245.5 | 80.3 | 80.3 / 0% | 0.69/3 | 0.0 |
| 10 | off | conservative | 52.5/152.9 | 7.7/12.4 | 235.4 | 80.0 | 80.5 / 0% | 1.01/2 | 32.9 |
| 10 | off | shared | 61.2/253.6 | 8.7/26.1 | 320.7 | 80.3 | 80.8 / 0% | 1.28/2 | 63.3 |
| 40 | cold | conservative | 2004.0/3328.1 | 17.4/28.2 | 3410.6 | 102.9 | 84.5 / 100% | 1.90/2 | 200.5 |
| 40 | cold | shared | 1313.6/2865.9 | 31.5/52.7 | 2981.2 | 108.4 | 123.7 / 100% | 3.58/4 | 0.0 |
| 40 | hot | conservative | 1365.4/2591.6 | 14.1/21.1 | 2658.3 | 122.8 | 115.4 / 100% | 1.90/2 | 150.8 |
| 40 | hot | shared | 1662.8/3386.2 | 37.2/61.5 | 3571.5 | 101.9 | 90.7 / 100% | 3.56/4 | 0.0 |
| 40 | off | conservative | 1359.9/2535.7 | 7.9/13.5 | 2596.0 | 143.7 | 138.1 / 100% | 1.93/2 | 151.4 |
| 40 | off | shared | 1386.9/2680.2 | 9.6/14.9 | 2736.3 | 119.8 | 116.4 / 100% | 1.94/2 | 152.8 |
| 100 | cold | conservative | 2173.9/4494.3 | 15.8/26.7 | 4553.5 | 108.8 | 134.0 / 100% | 1.90/2 | 198.3 |
| 100 | cold | shared | 1332.0/2926.0 | 26.5/36.6 | 3015.9 | 143.6 | 150.7 / 100% | 3.59/4 | 0.0 |
| 100 | hot | conservative | 1800.2/4204.4 | 17.3/33.9 | 4258.5 | 112.1 | 136.6 / 100% | 1.91/2 | 190.8 |
| 100 | hot | shared | 1921.1/3848.7 | 35.3/63.0 | 4095.7 | 102.3 | 113.4 / 100% | 3.66/4 | 0.0 |
| 100 | off | conservative | 2190.5/3952.8 | 9.5/19.1 | 4016.4 | 133.3 | 70.2 / 100% | 1.93/2 | 216.5 |
| 100 | off | shared | 1503.0/2804.7 | 7.5/10.8 | 2859.8 | 156.7 | 103.1 / 100% | 1.94/2 | 119.6 |

共享策略在缓存开启的高载场景将 active 峰值从 2 提升至 4，最大抵扣 24 页重复预约（40 页未抵扣额度，对应约 16 页实际承诺）；这不是释放了 24 页已分配显存，物理池仍固定预分配。100 请求/s 的热缓存容量等待请求数从 32 降至 0，但 TPOT 变差，服务吞吐没有稳定获益。容量 Wait 为零也不代表没有排队：请求仍可能在等待调度槽位。缓存关闭时没有抵扣，吞吐仍存在明显轮次波动，所以不能把所有策略差异都归因为共享优化。

[扫描原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-sweep.jsonl.gz) · [完整分位数、吞吐范围和配置](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-sweep.jsonl.summary.json)

## 固定缓存预算的批量空间诊断

hot、40 请求/s、每配置 3 × 256 请求，物理池 20/64 页交错测量，缓存预算始终 20 页。12 个案例、3,072 个请求全部通过；每轮到达跨度约 6.4 秒。诊断二进制新增现有回退计数及缓存预算参数，指纹单独记录。

| 物理页 | 准入 | 服务 tok/s（范围） | 到达 tok/s / 积压 | TPOT p50 | decode 成功批次 / 回退 | 平均 active | 容量等待请求数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | conservative | 122.3（121.7–132.3） | 125.0 / 100% | 15.9 | 1 / 887 | 1.93 | 128 |
| 20 | shared | 122.3（109.9–138.6） | 127.0 / 100% | 32.0 | 1 / 512 | 3.61 | 0 |
| 64 | conservative | 317.1（267.8–317.7） | 316.8 / 58% | 11.6 | 530 / 0 | 3.80 | 0 |
| 64 | shared | 317.8（300.8–319.1） | 317.2 / 77% | 11.6 | 533 / 0 | 3.75 | 0 |

20 页池虽然保证请求最终可完成，但缓存/COW 会消耗当前空闲页。prepare_batch 保持原有“不驱逐缓存”的约束，空间不足时回退串行；顺序 append 则能按既有 LRU 驱逐并前进。64 页池在相同缓存预算下消除了批量回退，两种策略吞吐接近 320 token/s 的输入需求。大池吞吐贴近输入需求，积压也没有在所有轮次全程持续；尚未通过更高到达率的长窗口复核其饱和上限。

依据回退计数、固定缓存预算的物理池对照及代码路径，当前主要限制是批量准备时的瞬时物理页空间。回退计数也包括其他准备/验证失败，工具没有新增逐原因计数，因此这一归因是由对照支持的判断，并非逐次 GPU 时间线证明。

[诊断原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-headroom.jsonl.gz) · [诊断完整汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-headroom.jsonl.summary.json)

## CPU/CUDA 生命周期压力

性能实验结束后才启动压力测试。两后端压力进程并行运行，各至少 300 秒、32 波；这里仅据其正确性与资源数据验收，不把并行压力运行的吞吐当性能基线。原生压力工具沿用逐请求 logits 路径，已确保调用共享感知准入。每波含四个 Length、一个 EOS、两个取消及一个预期容量拒绝，并周期性清空缓存。

| 后端 | 持续秒数 | 波次/请求数 | 峰值容量承诺/池页数 | 最大共享抵扣页数 | 主机私有内存首尾窗口差 MiB |
|---|---:|---:|---:|---:|---:|
| cpu | 302.92 | 34/272 | 24/24 | 3 | 0.369 |
| cuda | 300.49 | 556/4448 | 24/24 | 4 | 0.125 |

没有非预期终态、输出不一致、重复事件、无进展、超额预约或最终 KV/页表残留。每波结束预约为零，clear/shutdown 后物理页归零。主机内存并非必须严格不变：Engine 保存历史请求 ID，分配器也可能保留内存；这里报告实际变化，不以五分钟测试宣称无限期无泄漏。

[CPU 压力汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-soak-cpu.json) · [CUDA 压力汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-soak-cuda.json)

## 回归与下一步

CPU CTest 56/56、CUDA CTest 65/65、Python 24/24 通过。CTest 的 MSYS Python 曾在加载标准库 runpy 时失败，改用项目现有 venv 后通过；该问题发生在测试代码执行前。git diff --check 通过。证据：[CPU 日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-cpu-tests.log)、[CUDA 日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-cuda-tests.log)、[源文件指纹](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/shared-capacity-sources.json)。

下一步优先研究批量执行前的物理页空间准备、COW 工作页保留或缓存占用控制，保持发布顺序、LRU/命中语义和失败回滚，再重跑本基线。不能直接在 prepare_batch 中随意驱逐缓存，也不应从这次数据得出“扩大并发必然更快”或“应立即做调度/CUDA 重叠”的结论。此次未修改缓存驱逐或调度策略，未声称已经完成这个后续优化。
