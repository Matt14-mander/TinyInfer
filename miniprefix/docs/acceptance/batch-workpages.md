# 批量物理页准备验收（2026-11-24）

基于测量与压力验收提交 `ee19282` 的未提交实现。改动集中于 KVManager 的整批空间预检和缓存 LRU 只读引用快照；未增加 KV 池容量、抢占、异步调度或新 CUDA kernel。

## 实现与语义

先验证全部输入/预约，再模拟按 LRU 去除缓存引用后，空闲页能否覆盖所有扩页和同时存活的 COW 目标。固定引用不计作可回收页；同页多个缓存引用需逐个扣除；尾页变独占可取消 COW。计划不足直接回退且不驱逐。完整计划成功后按原 LRU 策略准备页面，GPU 启动前整批页面已由事务持有。

Engine 发布调用顺序保持原样，不提前发布未来行或跨过未 resident 请求的恢复边界。批次边界的驱逐时点、次数和最终命中统计可与旧串行回退路径不同。进入准备后的失败回滚恢复请求映射/已提交长度、释放工作页；已执行的驱逐效果保留，沿用普通 append 的约定。详细设计见 [批量物理页准备](../batch_workpages.md)。

## 回归

- CPU CTest 56/56，CUDA CTest 65/65，Python 25/25 通过。
- 新增边界覆盖多缓存引用共用物理页、固定页、整组不足零驱逐、独占尾页取消 COW、预约拒绝先于驱逐、LRU 相对顺序和发布时机。
- CPU/CUDA 实际 K/V 复制中途失败、同步后回滚/重试，以及 CUDA 非有限批量结果回滚、页表修复和后续前缀恢复通过。
- 真实 SmolLM2-135M 的 CPU/CUDA 容量专项（包含整页/非整页共享、取消、EOS、无进展拒绝、诊断保护）通过，清理后资源归零。

[CPU 日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/batch-workpages-cpu-tests.log) · [CUDA 日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/batch-workpages-cuda-tests.log) · [真实模型专项](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/batch-workpages-capacity.json)

## 同机修改前/后比较

RTX 4070 Laptop 8 GiB，SmolLM2-135M FP32。沿用 capacity 基线：共享准入、20 页物理池、20 页缓存（off 为 0）、页长 8、batch 4、token budget 32、chunk 16。四种合成 prompt 长度为 65/68/71/74，公共前缀 64 token，输出各 8 token。40 请求/s，每配置三轮 × 128 请求，按轮打乱 before/after 和缓存模式，配对使用同一到达 seed。18 个案例、2,304 请求全部通过逐 token 参考及资源清理检查。

TTFT/E2E 从计划到达计时，包含提交延迟与排队；TPOT 是请求内输出间隔均值。原生测量包含主机观测，不包含 tokenizer/worker IPC。加载、参考、预热及 prime 排除。下表是各轮分位数/吞吐的中位数，延迟单位 ms；范围为三轮服务窗口吞吐最小至最大。未锁频，不作显著性推断。

| 缓存 | 版本 | decode 成功批次/回退 | TTFT p50/p99 | TPOT p50/p99 | E2E p99 | 服务窗口 tok/s（范围） | 到达窗口 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| off | before | 437/0 | 1415.7/2713.6 | 7.1/8.0 | 2765.1 | 174.6（173.5–181.0） | 172.0 |
| off | after | 437/0 | 1337.9/2597.7 | 7.0/7.5 | 2644.6 | 177.8（176.8–179.3） | 175.1 |
| cold | before | 0/228 | 1583.6/3144.3 | 24.9/26.6 | 3238.8 | 159.9（157.6–162.1） | 158.6 |
| cold | after | 321/0 | 17.8/28.3 | 9.3/10.7 | 99.1 | 319.6（319.5–320.0） | 320.5 |
| hot | before | 0/257 | 1594.3/3335.1 | 25.6/28.5 | 3484.1 | 154.3（148.9–155.2） | 156.6 |
| hot | after | 316/0 | 17.2/24.3 | 10.0/10.8 | 95.6 | 319.4（319.0–349.8） | 320.0 |

prefill/mixed 回退在这组负载的所有配置中均为 0。固定物理池峰值仍为 20 页，没有通过隐式增加 KV 页数获得收益。

冷/热缓存的 decode 回退在修改后三轮均为 0；服务吞吐由约 160/154 提高至约 320/319 token/s。关闭缓存的批量次数不变、吞吐范围重叠，因此不声称 off 模式有性能提升。

修改后的冷/热吞吐已接近 40×8=320 token/s 的输入需求，不能把该值作为新的饱和吞吐上限。TTFT 从秒级降到几十毫秒主要因为同一到达率下不再持续积压，不能解释为单请求 prefill kernel 加速了相同比例。

存在缓存复用代价：每轮热缓存复用 token 中位数从 8,750 降到 8,443，forward token 从 1,042 升到 1,349。整批空间准备可能提前驱逐更多旧引用，但本负载中批量执行收益超过了额外计算。不同前缀分布、页池和到达率仍需复测。

首次修改前基线进程超时，未产生有效样本；之后先做短程复现，再重跑完整 18 案例矩阵。这里没有选择性删除矩阵内的慢样本。修改前/后可执行文件与模型 SHA256 均记录在原始数据头部及汇总中。

[原始时间线](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/batch-workpages.jsonl.gz) · [完整指标与指纹](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/batch-workpages.jsonl.summary.json)

复现：

```text
python miniprefix/benchmarks/capacity.py --binary AFTER --before-binary BEFORE --model MODEL.mpf --backend cuda --rates 40 --requests 128 --repeats 3 --policies shared --output batch-workpages.jsonl.gz
```
