# 成本观测与收益测量验收（2026-10-29）

已补齐独立成本接口、可复现实验及 CPU/CUDA 验证。测量方法和字段边界见
[协议](../partial_prefix_costs.md)。所有结果是 SmolLM2-135M-Instruct FP32，RTX 4070 Laptop，
CUDA 12.5.1、MSVC 14.29；模型/worker/script 哈希与环境保存在原始 JSON。

## 数据与异常处理

- [首轮完整表格](partial-prefix-benefit.md) / [原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/partial-prefix-benefit.json)：CPU/CUDA
  每组合 5 次正式测量及 1 次 profiling，共 144 样本。
- [CUDA 独立复测](partial-prefix-benefit-cuda-confirm.md) / [原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/partial-prefix-benefit-cuda-confirm.json)：
  每组合 6 次正式测量及 1 次 profiling，共 84 样本，off/cold/hot 首位各出现两次。
- 总计 228 样本，输出、精确命中量、forward 计数与资源检查全部通过。每个组合的 COW 页数/
  字节数在正式轮次与 profiling 中一致。耗时插桩关闭时所有耗时字段为零。

首轮 CUDA repeat=0 的 cold worker 中，四种负载的端到端时间分别为 6109.64、8030.53、
7420.01、7622.95 ms，显著偏离其余样本。输出及计数均正确，原因未定位，不能归因于缓存
算法或设备带宽。没有删除这些点；所有 min/max、时间戳和配对比值均保留。随后单独运行同一
代码/模型/配置的 CUDA 复测，没有并行构建、测试或其他由本任务启动的 GPU 工作；未复现
秒级长尾，正式请求最大 201.76 ms。两组数据分别报告，不混合挑选有利样本。

该机器是桌面 WDDM 环境，未锁定频率，也未证明排除了其他系统活动。5/6 次样本不足以
给出可靠 p99/SLA；本次给出可复核的中位数、范围与配对结果，不宣称精确的稳定百分比收益。

## 主要发现

CUDA 复测的多轮续接（prompt 41 tokens，复用 38，输出 8）：

|模式|TTFT 中位数 ms（min–max）|TPOT 中位数 ms|单请求输出 tok/s 中位数|
|---|---:|---:|---:|
|off|27.42（21.23–36.52）|9.00|88.70|
|cold|26.99（22.97–35.13）|9.32|87.35|
|hot|9.41（8.22–12.55）|8.77|112.76|

1. **首 token 收益可复现。** 多轮 off/hot TTFT 配对加速比中位数，首轮 2.585×、复测 2.984×。
   CPU 对应值为 4.742×。这些是相对关闭缓存的全部复用收益，不是相对整页缓存的增量收益。
2. **持续生成和吞吐收益较小且不稳定。** 多轮 CUDA hot/off 吞吐配对比为 1.117×、1.159×；
   两组 TPOT 中位数的变化方向不同。页内分叉吞吐配对比从 1.323× 变为 0.985×，不能宣称
   此负载有稳定吞吐提升。配对比中位数不等于两个模式中位数相除。
3. **零共享不应期待收益。** CUDA 零共享配对吞吐比首轮 1.083×、复测 0.963×，CPU 为 0.832×；
   全部复用 token 为零，但仍产生 6 次 COW、1.318 MiB 复制。小幅正差不能当成缓存加速。
4. **COW 复制阶段值得优先优化。** 多轮 hot 每次有 8 个替换页、3.955 MiB 的 K+V 有效复制。
   两次独立 profiling 的 CUDA 复制区间累计为 12.308 / 14.811 ms，查找+发布主机时间仅约
   41 / 50 µs。CPU 同负载复制约 0.786 ms。profiling 只有每组一次，不能当成稳定分布，
   也不能与无插桩端到端数据直接相减。

当前 30 层模型按层分别提交 K 和 V，一次 COW 有 60 个 memcpy 调用；多轮 hot 的 8 次
COW 共 480 个调用。事件跨度包含提交间隙，不能据其反推纯显存带宽。基于调用数量与观测
跨度，下一步优先验证使用二维/批量复制合并这些小提交，再评估降低发布频率或合并旧快照，
而不是先重写前缀索引。该建议是依据本次证据的工程判断，尚未验证合并复制的实际收益。

hot prime 成本未计入请求延迟，需要后续请求摊销；吞吐指标是单请求输出 token/s，没有并发
饱和到达流。CPU/GPU 加载、tokenization、warmup、统计查询均不在测量区间内。

## 回归与证据

- CPU 干净构建、完整 CTest **56/56**：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/cost-cpu-tests.log)。
- CUDA 干净构建、完整 CTest **65/65**：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/cost-cuda-tests.log)。
- 新增精确复制字节/尝试计数、失败后保留工作计数、重复启用计时、关闭计时后继续复制但
  时间不增长、资源清理；最终追加的关闭计时场景经过 CPU/CUDA COW 专项与 Python 指标测试。
- 协议解析/响应编码测试覆盖新命令，旧握手与 25 字段 STATS 保持兼容。
- 最终 CUDA Compute Sanitizer：应用完成标记、**0 errors / 0 bytes leaked**，含 event 生命周期
  和计时开关测试：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/cost-memcheck.log)。
- [源文件哈希](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/cost-source-sha256.json)；实验 JSON 的 worker/script 哈希已与当前文件核对。

本次没有修改缓存策略或模型数值路径，没有把 profiling 时长计入正式 TTFT/TPOT 汇总。
