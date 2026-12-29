# Phase 5 — Hardware Backends

- 规划日期：2026-10-11（Asia/Shanghai）。
- 状态：截至 2026-10-20，5.0–5.4 初始静态 FP32 范围已收口：Mac Metal 与 ROG CUDA 的正确性及各自冻结目标性能门槛均通过。下文保留历史阶段记录。
- 基线：`924a7e2`，Phase 4.5 静态 FP32 CPU 优化收口。

## 核心目标

让同一个静态 FP32 Model 在 CPU 和 GPU 上执行，形成可复用的设备执行计划，
明确内存驻留、数据传输、执行完成和回退行为，并用真实设备上的端到端测量验收。
沿用现有 ONNX 导入、Graph 优化和 CPU 参考路径。

Phase 4.5 已完成其测量支持边界内的验收；其 Auto 白名单不是 GPU 选择规则。
Phase 4.5 基线的 Backend 只按 OpType 判断支持，ExecutionContext 使用可被 CPU 直接访问的
Tensor/Buffer，Executor 按主机步骤释放中间值。CUDA/Metal 目前只有占位说明。
因此首个工作项是补齐设备运行时契约，随后完成一个后端的模型执行闭环。

## 开发顺序

| 子阶段 | 开发目标 | 交付与退出条件 |
| --- | --- | --- |
| 5.0 设备契约 | 设备身份、节点能力判断、设备分配/复制、执行完成与资源生命周期 | 设计 ADR、CPU 适配测试、目标 GPU/驱动/SDK 清单；禁用 GPU 时现有 CPU 构建和 API 可用 |
| 5.1 首个 GPU 后端 | 分配与传输、单执行队列、矩阵与逐元素算子 | 真机单算子数值测试、错误路径和资源释放检查通过 |
| 5.2 Prepared GPU 模型 | 常量权重上传一次、设备中间值驻留、复用执行计划与激活缓冲 | 两个 ONNX fixture 全图在 GPU 执行，重复绑定/运行/取出结果正确，回退可解释 |
| 5.3 性能验收 | GPU 执行与真实应用端到端测量，CPU 对照、交叉点分析 | 冷/热启动、传输、同步、内存和 p50/p95 报告；达到预先固定的目标工作负载门槛 |
| 5.4 第二 GPU 后端 | 用同一契约接入 Metal 或 CUDA 的另一方 | 同一组模型/语义/生命周期测试跨后端通过，独立实机性能报告 |

2026-10-11 的 [Phase 5.0 验收](../acceptance/phase5.0.md)确认当前 Mac 的
Intel Iris Plus Graphics 645、Metal 命令队列及运行时 shader 编译可用。
首个后端改为 **Metal**，继续在 Mac 开发；CUDA 作为第二后端，在 ROG 硬件/工具链
采集后接入。ROG GPU 条件尚未核实，不阻塞 Mac 的 Phase 5.0 收口。
两个 GPU 后端顺序实现。5.0–5.3 是首个交付里程碑；Phase 5 完整收口包含 5.4。

## 5.0 必须明确的运行时契约

1. **能力判断**：根据节点、dtype、shape、layout、属性及设备判断支持，返回原因。
   保留现有 CPU 入口，避免仅凭 `supports(OpType)` 承诺所有输入都支持。
2. **内存边界**：主机 Tensor 保持既有深拷贝/视图语义。设备分配使用明确的设备
   资源表示和传输接口，设备指针不能伪装成可供 `Tensor::at()` 解引用的主机内存。
3. **完成语义**：首版公开同步推理接口，内部使用一条队列/stream；返回主机结果前
   等待执行和复制完成。异步任务引用的资源必须保持到完成，不能仅按主机循环步数释放。
4. **准备与运行**：不可变设备权重和计划可复用，各 context 拥有独立可写激活。
   设备初始化、权重上传和算子准备与 warm run 分离；记录上传/分配/回退计数。
5. **回退策略**：GPU 严格模式在准备阶段报告不支持节点；允许回退时首版整模型
   使用现有 CPU Prepared 路径，并记录原因。逐节点混合执行和跨设备图分区留待后续。
6. **失败与构建**：GPU 支持可选构建；无设备、SDK 缺失、复制/执行失败有明确诊断。
   执行失败不静默重跑 CPU；无 GPU 构建继续可运行 CPU 全套测试。

## 首个 GPU 算子范围

- 静态 FP32、rank-2 MatMul、Gemm、FusedGemmActivation，以及 Add、ReLU、Tanh、Softmax。
- 以现有 `phase3_mlp_gemm.onnx` 和 `rl_actor_mlp_tanh.onnx` 为模型验收样本；
  增加计算量更大的矩阵/MLP 工作负载，避免仅以微型模型评价 GPU 加速。
- 覆盖 transA/transB、alpha/beta、既有 bias 广播、尾部、零尺寸和运行时输入变化。
  非连续输入可在边界显式整理；相应复制必须计入诊断与端到端时间。
- CUDA 首版矩阵计算优先接入 cuBLAS，自有 kernel 实现必要的 bias/激活/逐元素操作。
  优先完成正确模型路径，后续再按测量结果开发自有矩阵 kernel。
- 能力不支持的属性/布局必须拒绝或按显式整模型策略回退，不静默改变语义。
- 首轮采用明确的 FP32 计算策略，避免默认降精度导致参考比较失真。

## 验收边界

### 正确性与资源

- CPU 原有完整测试通过；GPU 算子、两个真实 fixture 及准备/运行集成测试真机通过。
- Fixture 保留现有 `1e-5` 独立参考门槛。矩阵对比先沿用
  `1e-5 * (1 + abs(reference))`；若不同归约次序需要其他门槛，必须依据误差分析
  单独制定，不能遇到失败后整体放宽。
- 明确 NaN、Inf、signed zero 和 ReLU 语义；改变输入、动态权重/bias、零 K、
  重复运行、context 隔离、计划销毁后的资源存活和失败清理有覆盖。
- 稳态运行不重复上传常量权重；GPU 支持图的中间结果保持设备驻留。
- 设备测试不能被“编译成功”或 CPU mock 替代；未执行的硬件明确标为待验收。

### 性能

- 分别报告导入/准备、首次执行、设备完成时间、H2D/D2H 复制和
  **输入在主机 → 推理 → 独立主机输出**的 warm 端到端时间。
- GPU 计时包含等待工作完成；不以 kernel 提交时间作为执行时间。
  分阶段诊断不能直接相加替代实测端到端延迟。
- 对照当前 CPU Prepared Auto；同模型、输入、精度、结果所有权约定。
  增加设备驻留计时作为诊断，不能据此宣称主机调用端到端加速。
- 固定目标硬件和矩阵/MLP 用例后至少三次独立进程复测，记录 warmup、采样、
  顺序、p50/p95、内存、GPU/驱动/SDK及源码版本，保留全部结果。
- 首个 GPU 交付的建议性能门槛：至少一个预先选定的中大工作负载，两轮独立
  测量的 warm 端到端 p50 加速比中位数均达到 **1.2×**；5.0 确认并冻结门槛。
  同时审查 p95，不要求微型模型一定加速，报告 CPU/GPU 适用交叉点。
- 对未走 GPU 的 CPU 回退控制，调查可重复超过 5% 的新增延迟回退。

## 本阶段不扩大的范围

动态 shape、Transformer/KV cache、Conv、Int8/FP16、CPU 多线程、自有高性能 GPU
GEMM、自动调优、多 GPU、并发多 stream 和通用 MLIR lowering 均属于后续独立工作。
Phase 4 的这些延期能力保持在路线图中，不阻塞本次静态 FP32 GPU 里程碑。
设备后端先消费现有 Graph/Prepared 表示；出现实际 lowering/codegen 需求时再引入低层 IR。

## 技术依据

- [CUDA 异步执行](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)：执行完成、传输与同步契约。
- [cuBLAS](https://developer.nvidia.com/cublas)：首版 CUDA 矩阵库路径。
- [Metal 资源](https://developer.apple.com/documentation/metal/resource-fundamentals)：设备资源与存储边界。
- [Metal 命令结构](https://developer.apple.com/documentation/metal/setting-up-a-command-structure)：提交与完成语义。


## Phase 5.0 收口（2026-10-11）

已实现设备身份、节点能力查询、模型预检/整模型 CPU 回退、独立设备资源、
完成状态/资源保活、CPU 分配复制与请求计数。现有 Tensor 和 CPU 执行入口保留。
详情与测试见 [验收记录](../acceptance/phase5.0.md) 和
[ADR-0007](../decisions/0007-separate-device-resources-and-completion.md)。

首个 Metal 性能目标冻结为静态 FP32 `Gemm + vector bias + ReLU`：
M=128，K=N=1024，alpha=beta=1，transA=transB=0；新增 M=64、K=N=512
控制及现有两个 ONNX fixture。目标工作负载两轮独立测量、每轮至少三个进程，
warm 端到端 p50 加速比中位数须 >=1.2；p95 延迟中位数不得比 CPU 基线增加超过 5%。
CPU 回退控制沿用 5% 中位数回退门槛。比较同输入、输出所有权、FP32 策略，
记录每个进程及离群点；目标未通过时不更换目标掩盖失败。
该门槛是 Phase 5.3 验收目标，不是本阶段已取得的 GPU 性能结果。

下一步 Phase 5.1：可选 Objective-C++ Metal 模块、设备分配/传输/完成适配，
先完成真机复制与逐元素 kernel，再推进矩阵及必要算子。
shader/pipeline 在准备阶段创建，编译成本单独报告，不能混入 steady-state timer。


## Phase 5.1 收口（2026-10-12）

按用户确认优先完成 Mac Metal。可选 Objective-C++ target、private buffer/staging
复制、完成与错误保活、实际布局检查，以及 Add/ReLU/Tanh/MatMul/Gemm/
FusedGemmActivation/Softmax 的初始 FP32 device kernel 已实现。
Metal 开启实机全套 45/45、CPU-only 43/43、native CPU 参考 GPU 定向 2/2、
宿主 ASan/UBSan GPU 定向 2/2 通过，启用 API Validation，无 GPU skip。
248 个数值/边界用例包含两个 ONNX fixture 的三个独立参考输入。
见 [Phase 5.1 验收](../acceptance/phase5.1.md) 与 [架构](../architecture/metal_backend.md)。

当前提供显式设备算子接口，尚未提供正式 GPU Model/context API。初始矩阵/Softmax
kernel 是正确性实现，性能不在本轮验收范围。下一步按 5.2 建立设备权重/步骤准备、
每 context 激活、重复输入绑定、独立主机输出与完整模型回退；5.3 再测端到端收益。

## Phase 5.2 完成记录（2026-10-12）

Prepared Metal Model/context、常量一次上传、独立设备激活 arena、完成后复用、整图 CPU Auto 回退已实现。两个 ONNX fixture 实机结果通过 CPU/golden 对照；详见 [验收记录](../acceptance/phase5.2.md)。下一阶段拆分准备、输入上传、设备运行、输出下载和端到端耗时，尚未声明 GPU 加速收益。

## Phase 5.3 首轮交付（2026-10-13，性能验收未通过）

端到端/分阶段/驻留基准、两轮六进程采样工具、原始数据与报告已交付。
首次测量定位并修复 CPU 回退的重复输入复制；两版各六个进程复测，共十二个进程。
修复后回退 p50 延迟比为 0.938/1.028，通过 5% 门槛。
冻结目标的 p50 加速比为 1.027/1.029，未达到 1.2；第二轮 p95 比为 1.070，超过 1.05。
Phase 5.3 保持未验收状态；下一步调查输入/输出传输成本及 p95 波动，随后按相同门槛复测。
详见 [开发与测量协议](phase5.3.md)、[Mac 性能报告](../benchmarks/mac-metal-phase5.3.md)
及 [验收状态](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/acceptance/phase5.3-verification.json)。本轮不宣称 GPU 端到端加速达标。

### Phase 5.3 传输优化复测（2026-10-13）

直接从 Tensor Buffer 上传、直接下载到独立 Tensor、命令完成后复用 native staging 已实现。
Release 实机 46/46、Metal ASan/UBSan 3/3 通过；同门槛六进程复测通过数值与资源检查。
目标 p50 加速比 0.995/1.073，第一轮 p95 比 1.127，仍未达到验收门槛；CPU 回退门槛通过。
p95 单独诊断发现设备命令和主机等待均有波动，且记录到较高系统负载；尚不能归因于单一原因。
资源成本降低已验证，但不宣称端到端性能稳定提升。下一步应在空闲 Mac 条件复测原门槛。
详见 [传输优化与 p95 报告](../benchmarks/mac-metal-phase5.3-transfer.md)。

## Phase 5.4 启动（2026-10-13）

用户确认先完成 Mac 可开发验证部分，之后转到 ROG 本机推进 CUDA。
本轮交付 SDK-free CUDA 算子准备契约、cuBLAS 矩阵映射描述、773 个 CPU 解释对照用例、
两个 fixture 静态检查与 ROG 环境采集/实施计划。此模块不是可执行 CUDA 后端。
详见 [Phase 5.4 计划](phase5.4.md) 与 [Mac 准备层交付](../acceptance/phase5.4-mac-preparation.md)。
CUDA stream/event、真实算子、Prepared context 及性能验收保留到 ROG；
Phase 5.3 Metal 性能门槛未通过的状态保持不变。

### ROG 原生资源首段（2026-10-16）

经用户授权，已部署隔离 CUDA 12.5.1 并使用已有 MSVC 14.29，保留旧 SDK 和驱动。
原生 stream/event、设备分配、pinned staging 复制与完成保活已实现；CUDA ON
实机全套 47/47、CPU-only 45/45，两项 Compute Sanitizer 检查零错误、零泄漏。
独立 NVCC kernel/cuBLAS 探针通过，不等于正式算子或模型后端已完成。
下一步接入原生算子、Prepared context 和性能验收；见[验收记录](../acceptance/phase5.4-rog-runtime.md)。

### ROG 正式算子首版（2026-10-18）

初始七类 FP32 CUDA 算子已接入 cuBLAS 与自有 kernel；773 映射用例由 GPU
真实执行，总计 1032 数值/模型链用例通过。CUDA ON 全套 48/48、CPU-only
45/45，三项原生 memcheck/full leak 检查零错误、零泄漏。下一步是 Prepared
CUDA 模型（常量驻留、独立 context、arena 和整模型回退），之后做性能验收。
见[算子验收](../acceptance/phase5.4-rog-operators.md)；不改变 Mac 5.3 未达标状态。

### ROG Prepared CUDA 模型（2026-10-18）

模型快照、常量一次上传、独立 context 输入/activation arena、完成安全复用、
变化绑定及输出副本已实现；Strict 默认，显式整模型 Prepared CPU Auto 回退带原因，
CUDA 执行错误不重放。共享 plan 的 context 仍须外部串行调用。
实机全套 49/49、CPU-only 45/45、Prepared 专项 memcheck/full leak 零错误零泄漏。
详见[验收记录](../acceptance/phase5.4-rog-prepared.md)。下一步是冻结 ROG 性能目标并测量，
不是将 Phase 5.4 或 Phase 5 整体标记完成。

### ROG 固定性能目标通过（2026-10-18）

随后按[预冻结协议](phase5.4-performance.md)完成两轮各三进程实测，目标
M=128/K=N=1024 的 host-to-host E2E p50 加速为 10.62x/10.26x，p95 和整模型 CPU
回退门槛均通过。小 ONNX fixture 仍 CPU 更快；内存报告区分逻辑 payload、进程 working
set 和 WDDM 设备级快照，不声称精确每进程显存峰值。见[ROG 性能与内存报告](../benchmarks/rog-cuda-phase5.4.md)。
这收口 ROG 初始模型/固定目标范围，不改变 Mac 5.3 未达标和 Phase 5 整体未完成状态。

### ROG 静态 CPU 回退冷启动修复（2026-10-18）

已知不支持的模型在 CUDA runtime/handle 创建前完成 SDK-free 否定检查和整模型 CPU 验证；
Strict 直接报告静态原因，正向结果仍须经过真实设备检查。隐藏设备的六个 cold-only
进程 prepare 中位数 34.15 µs；context probe 证明静态回退不激活 primary context。
全套 51/51、CPU-only 45/45、memcheck 零错误/泄漏；原六进程性能门槛复测通过。
详见[修复验收](../acceptance/phase5.4-rog-cold-fallback.md)。

## Mac Metal 收尾（2026-10-20）

沿用传输优化后的算子、精度、固定目标和原两轮六进程协议复测。两轮 target
p50 加速比中位数为 1.226x / 1.234x，p95 GPU/CPU 比为 0.791 / 0.779，
CPU fallback p50 比为 1.003 / 1.002，全部通过。当前 Release 实机全套 48/48、
Metal 宿主 ASan/UBSan 3/3 及 CPU-only 回归记录见[收尾验收](../acceptance/phase5.3-closeout.md)。

Phase 5.3 按本机冻结目标通过；结合已验收的 ROG 5.4，Phase 5 初始静态 FP32
硬件后端范围收口。未覆盖 Apple Silicon、动态 shape、Transformer/Metal KV、
FP16/Int8、多队列并发、通用图分区或所有模型加速；这些不由本次性能结果推导。
