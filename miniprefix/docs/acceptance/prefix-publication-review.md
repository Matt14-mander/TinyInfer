# 前缀发布与快照优化验收（2026-11-04）

同机旧/新 CUDA worker 交替执行，原样复用上一轮四类负载及 off/cold/hot 基线。
每组合 6 次正式测量、3 次独立 profiling，共 216 个样本全部通过；旧 worker 为 d670742，哈希与上一轮新 worker 一致。
所有配对样本的输出、复用/forward 数以及完整前后 STATS 均一致（包括引用资源、淘汰、上传量与分配计数）。COW 次数与字节保持一致。

## 主机元数据微基准

相同 MSVC 14.29、/O2 /MD /DNDEBUG /EHsc /std:c++17，分别链接 d670742 与当前 prefix_cache.cpp。
三轮交替旧/新进程，每轮含每场景 10 个计时组；每组 10000 次发布，另有不计入的 warmup。
表中耗时是 30 个组内平均值的中位数；分配计数仅在 publish 循环内统计。

|场景|旧/新 ns/发布|旧/新分配次数/发布|
|---|---:|---:|
|repeat|686.09 / 187.11|0.0000 / 0.0000|
|snapshots|1227.12 / 473.17|5.9904 / 0.0000|
|branches|10148.65 / 9179.42|198.0000 / 160.0000|

repeat 是 32 页相同历史重复发布；snapshots 是共享 32 页前缀的 96 个尾快照轮换；branches 是 96 个根不同的分支轮换。
源元数据事先构造并保持存活，不执行模型计算、payload 复制或 IPC。快照轮换进入稳定淘汰后可复用全部新增索引分配；此结果不表示冷缓存首次发布零分配。
优化保留所有逻辑快照。每个节点增加 depth，另保留一个非拥有路径 vector 和最多各一个空闲叶/lookup 节点；clear 释放空闲节点但保留路径 vector 容量。

## 真实模型端到端对比

SmolLM2-135M-Instruct FP32，RTX 4070 Laptop，页长 16、上下文 128、KV 64 页、缓存 32 条目、每请求输出 8 tokens。
TTFT/TPOT/tok/s 为不插桩轮次的中位数；发布 µs 为独立 profiling 中每请求 8 次发布的总耗时中位数。
配对吞吐比先逐轮求新/旧再取中位数，不等于两个吞吐中位数相除。

|负载|模式|旧/新 TTFT ms|旧/新 TPOT ms|旧/新 tok/s|旧/新发布 µs*|配对吞吐比|
|---|---|---:|---:|---:|---:|---:|
|identical-tail|off|18.090 / 19.612|8.387 / 8.210|103.13 / 104.85|2.70 / 4.00|1.007|
|identical-tail|cold|21.198 / 15.464|9.249 / 7.314|88.95 / 119.37|20.60 / 37.90|1.273|
|identical-tail|hot|7.827 / 9.104|8.324 / 7.860|122.32 / 121.69|13.00 / 11.50|0.979|
|multi-turn|off|26.859 / 26.059|8.032 / 8.133|95.28 / 98.78|2.30 / 4.30|1.021|
|multi-turn|cold|25.395 / 26.279|7.684 / 8.546|101.39 / 92.99|35.70 / 24.60|1.014|
|multi-turn|hot|10.629 / 8.909|10.283 / 7.872|98.73 / 123.83|54.30 / 24.80|1.249|
|in-page-branch|off|18.177 / 18.361|8.048 / 8.144|107.22 / 106.76|2.70 / 6.00|1.101|
|in-page-branch|cold|18.959 / 18.398|8.052 / 7.572|107.10 / 112.05|23.40 / 25.20|0.966|
|in-page-branch|hot|11.577 / 10.213|10.159 / 8.150|98.73 / 119.74|64.30 / 35.90|1.168|
|zero-sharing|off|20.366 / 17.287|8.534 / 7.972|99.77 / 108.33|2.80 / 5.30|1.081|
|zero-sharing|cold|20.611 / 17.734|9.610 / 7.424|91.43 / 117.15|22.60 / 34.10|1.143|
|zero-sharing|hot|22.519 / 19.034|8.553 / 8.887|100.54 / 96.22|28.10 / 39.30|1.116|

*发布耗时是 KVManager 主机计时，包含元数据与引用操作；3 次 profiling 独立于正式延迟，不直接相减。
多轮 hot 的发布总耗时中位数 54.3→24.8 µs，减少约 54.3%；正式 TTFT 10.629→8.909 ms、TPOT 10.283→7.872 ms、吞吐 98.73→123.83 tok/s。
但几十微秒的主机节省不足以解释毫秒级变化。off 对照吞吐比也有 1.007–1.101× 波动；identical-tail hot 与 in-page-branch cold 的配对吞吐比为 0.979×、0.966×，存在退化。
因此可以确认元数据发布与分配成本下降，不能据此宣称稳定的端到端加速或把表中的全部差异归因于该优化。
Windows/WDDM，未锁频或证明排除全部后台活动；保留所有原始样本与范围，无 p99/SLA 结论。吞吐为单请求输出吞吐，非并发饱和吞吐。
计时包含 submit/step IPC 与事件交付，不含加载、分词、warmup、hot prime 和统计查询。热缓存 prime 成本需要后续请求摊销。

## 回归与集成

- CPU 56/56、CUDA 65/65 全量回归通过，包含新增快照轮换、失败回滚与资源释放测试。
- 保留 15000 步随机 oracle 差分，新增 4 种容量各 500 轮的重复发布、长短切换、分叉、剪枝与节点复用差分。
- 独立 Transformers CPU FP32 eager 对照通过：44 个生成用例与 196608 个 logits，覆盖 CPU/CUDA 及缓存开关。
- CUDA memcheck：应用所有测试段执行完成，零错误、零泄漏。
- 开发期间实现被纳入 ea25f88，随后合入 1f9baa0 的历史测试。合并测试原先期待整页复用的 4 tokens，修正为现有非整页语义的 7 tokens；保留首步完成与终态事件检查，并在当前 HEAD 重跑全量回归。

[原始端到端数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-comparison.json) · [CPU 日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-cpu-tests.log) · [CUDA 日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-cuda-tests.log) · [memcheck](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-memcheck.log) · [独立数值对照](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-generation-history.json)
[微基准汇总及原始组样本](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-micro-summary.json) · [源文件与验收哈希](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/prefix-publication-source-sha256.json) · [实现与复现说明](../prefix_publication.md)
