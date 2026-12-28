# 开发路线与验收

CPU W8A8 的 [P11.7 批量 Prefill 验收](../../docs/benchmarks/cpu-prefill-acceptance/README.md)
覆盖 Dense/Paged KV、变长追加、前缀命中、混合批次和跨版本 logits。后续调度工作的重点是
在保证缓存发布顺序的前提下改善可组批比例，并控制长提示对 Decode 尾延迟的影响。

2026-10-29：M0 已完成；M1 已有请求生命周期、独立 Scheduler、原生 runner、统一 KVManager，
已完成保守 KV 容量预约及请求级容量错误隔离，抢占重算未完成；
M2 已完成首个 SmolLM2-135M-Instruct CPU/CUDA 正确性闭环；M3 已有分页 KV/权重常驻
GPU、完整 forward 与设备增量页表更新，已接入部分页 COW 基础能力；M4 已建立无缓存 dense/paged FP32 基线，
已接入最小精确前缀缓存、增量 prefill 与冷/热 paired 实验；共享/混合/零共享八请求流的
45 进程 CUDA [收益测量](prefix_benefit.md) 已完成。M5 的完整页面共享、页面 LRU 已开始，
已完成 [精确页索引与 LRU 优化](prefix_index.md)；[长期压力测试与瓶颈测量](long_running_stress.md)
的历史验收与本次优化回归分别记录；已接入 [多轮生成历史完整页复用](generation_history.md)，
[部分页 COW 基础能力](partial_page_cow.md) 已实现，[非整页精确前缀缓存](partial_prefix_cache.md) 已接入。验收边界见 [精确前缀缓存](prefix_cache.md)、[真实模型](real_model.md)
和 [基线协议](baseline.md)，不把局部实现当整个阶段全部完成。

| 阶段 | 交付 | 验收门槛 |
|---|---|---|
| M0 架构骨架 | 目录、模块职责、初始请求类型、可选 CMake 入口 | SDK-free 契约可编译；原示例入口保留 |
| M1 引擎与参考路径 | Engine 状态机、ModelConfig、可配置微型 CPU runner；从示例提取 KV/调度接口 | EOS/长度/取消/失败/重算不重复输出；现有轨迹与数值回归 |
| M2 真实模型正确性 | 选定一种小型预训练模型架构、配置/权重/tokenizer；多层/多头/GQA 与必要 RoPE/RMSNorm/MLP | 真实权重 logits/Greedy 对独立框架参考；全前缀/增量/分块一致 |
| M3 GPU 完整执行 | GPU forward、权重与 KV 常驻、设备追加/COW/table 更新 | 实际设备对照通过；warm step 无完整 KV pool H2D；GPU 资源完成后安全复用 |
| M4 端到端基线 | 本地 CLI、生成事件流、冷/热测量、缓存关闭/开启对照 | 固定模型/精度/输入，重复测量 TTFT/TPOT/吞吐/显存；保留原始数据与环境 |
| M5 前缀复用优化 | 优化精确前缀索引与 LRU、合理驱逐、跨 generate 缓存、多轮/分叉工作负载 | 无跨上下文误命中；输出一致；命中、节省计算、内存与端到端收益均可解释 |

M1 可分批迁入现有 continuous batching、chunked prefill、共享/COW 和抢占机制；
M2/M3 保留这些机制的开关，以便隔离模型与设备问题。M5 优化已有前缀能力，不意味着
此前阶段要重复实现一套索引或禁用所有缓存验证。

首个真实模型已选定 SmolLM2-135M-Instruct 和 MPFX0001 FP32 权重格式，模型 revision
与数值结果固定于验收文档。首版只实现一种架构，模型准备工具需显式调用。
低精度执行按硬件和数值验证选择，FP32 CPU oracle 保留；量化不作为 M0/M1 的依赖。

CUDA Graph、CPU/GPU 异步重叠、量化、真实推测解码、HTTP、multi-GPU、PD 分离、
多模态与 MoE 均在 M4 基线之后按实际瓶颈安排，不纳入第一版承诺。

已完成[非整页缓存成本观测与收益测量](partial_prefix_costs.md)，结果与异常样本见[验收](acceptance/partial-prefix-cost-review.md)。
已完成[CUDA COW 跨层合并复制](merged_cuda_cow.md)，同机旧/新对比见[验收](acceptance/merged-cow-review.md)。
已优化[前缀发布路径与快照元数据分配](prefix_publication.md)，保持逐步发布及历史快照语义，测量结果见[验收](acceptance/prefix-publication-review.md)。
已接入首版[CUDA 跨请求 batched decode](batched_decode.md)，不改变 Scheduler 顺序，容量不足时回退逐请求执行。
CUDA 现已支持跨请求的变长 prefill 和 prefill/decode 混合计算，执行边界与同机基线见[验收报告](acceptance/packed-prefill-review.md)。
[持续到达测量](acceptance/sustained-arrivals.md)显示饱和下准入和计划生成占比很小。已接入 [GPU greedy 采样](acceptance/gpu-greedy.md)和[残差加法与 RMSNorm 融合](acceptance/residual-rms.md)，以逐 kernel 时间线和同机持续到达基线衡量收益。共享感知容量准入、前缀租约与批量工作页准备已实现；抢占恢复仍后置。保守容量准入保留为参考。保留历史 dense/paged 基线与独立框架 oracle，复用基线
对照正确性、实际跳过计算量、显存和端到端收益。

已增加可选[批量空间与缓存保留策略](batch_cache_balance.md)，Full 保持默认，Adaptive 通过连续前缀拆批控制即时回收成本；适用范围由配对混合负载测量确定。

已加入[有界等待队列、协作式超时与历史 ID 生命周期](request_lifecycle.md)，同步限制待消费事件额度；CPU/CUDA 和 Python 客户端均已接入。

分页 attention 已改为每个 query/head 一个 warp 的 FP32 归约，保持原 token 顺序与分页/COW 接口；
[形状扫描与端到端验收](acceptance/warp-attention.md)分别报告局部与整体表现。这一步尚未引入低精度、序列分块并行或 CUDA Graph。
