# 通用 Graph 的增量解码状态契约

[CPU Graph Transformer](../../tools/generate_graph_transformer.py) 提供两种静态尺寸的单头单层模型，运行完整序列，输出每个位置的 logits。本契约定义 CPU 增量执行对调用方可见的行为，数值基准沿用同一组权重、绝对位置嵌入和因果注意力。

## CPU 入口

```cpp
tinyinfer::cpu::DecoderPlan plan(model.graph());
auto sequence = plan.create_context();
auto first = sequence.prefill({0, 2}); // [5]，已提交两行
auto next = sequence.decode(4);        // [5]，已提交三行
sequence.reset();
```

计划从上述固定架构的图中按名称读取权重，校验形状和 FP32 类型，保存私有快照并打包投影矩阵。embedding 的 [V, H] 给出词表大小与隐藏宽度，position 的 [C, H] 给出容量，up_weight 的 [H, F] 给出前馈宽度。计划校验其余投影的对应维度，attention 分数乘以 1/√H。每个上下文各有一对 [C, H] 缓冲。prefill 按输入顺序暂存各行，仅对最后一行计算词表投影。可用 `projected_rows()` 观测累计实际 K/V 投影行数（含失败尝试）。可选 allocator 控制上下文 KV、工作区和返回的 logits 分配。测试通过在返回值分配时注入失败来覆盖提交前回滚。

上下文在创建时预分配四行隐藏状态、两行 attention 临时数据和两行 FFN 数据，共 `4 × (4H + 2C + 2F)` 字节。每步仅使用 attention 缓冲的前 L+1 个元素，直接读取 K/V 视图。reset 保留工作区。每次成功调用只向上下文分配器请求一次独立的 logits 存储。详见[增量解码基线](../benchmarks/cpu-incremental-decode.md)。

## 状态归属

| 所有者 | 数据 | 生命周期 |
| --- | --- | --- |
| 模型执行计划 | 图、权重、位置嵌入表、只读打包权重、容量及每层 K/V 布局 | 准备一次，多个序列共享。序列持有计划的有效引用 |
| 单序列解码上下文 | 每层私有 FP32 K/V 缓冲、已提交长度 L，以及私有执行临时区 | 创建时 L=0，一次服务一条序列。同一上下文的操作由调用者串行执行，销毁时归还资源 |
| 调用方 | prompt、采样策略、已交付 token、EOS 和停止条件 | 每次显式传入要计算的 token。返回的 logits 由调用方持有，后续调用和 reset 后仍有效 |

沿用 [Prepared CPU](cpu_execution_plan.md) 的计划与执行上下文所有权。增量状态属于专用解码上下文。普通 Graph 执行一次 forward 的语义保持可重复。KV 跨调用存活，应与可在每次 run 中复用的中间激活分开分配。

## 可观察操作

设 C 为最大上下文长度，词表大小为 V。上例 C=3、V=5。L 等于已经过 forward 并提交了全部层 K/V 的输入 token 数，也是下一个输入的绝对位置。状态由 L 推导。

| 操作 | 前置条件 | 成功结果 |
| --- | --- | --- |
| 创建上下文 | 计划可用 | L=0，所有层的可读前缀为空 |
| prefill(prompt) | L=0，1 ≤ prompt 长度 ≤ C，所有 ID 合法 | 提交整个 prompt，L 变为 prompt 长度，返回最后位置的 V 个 FP32 logits |
| decode(token) | 0 < L < C，ID 合法 | 仅对新 token 执行一行投影和前馈计算，查询历史 K/V，提交后 L 加一，返回该位置的 V 个 logits |
| reset() | 任意长度，当前调用已结束 | 所有层的可读长度同时归零。允许复用缓冲，重复 reset 等价 |
| 查询长度 | 上下文有效 | 获取 L，无状态变化 |

例如 prefill([0, 2]) 消费位置 0、1，返回位置 1 的 logits。即使调用方据此选出 4，此时 L 仍为 2。调用 decode(4) 才写入位置 2 并返回位置 2 的 logits，L 变为 3。下一次追加应返回容量错误，调用方仍可 reset 后处理新 prompt。

## 执行与提交

- 每层缓存已做 key/value 投影的向量。单头模型的 K、V 各为 [C, H]。调用入口只允许读取已提交区间 [0, L)。位置嵌入使用绝对位置，重置后从第 0 行重新开始。
- 一次输入 T 个 token 时，先检查 ID 和 T ≤ C − L，再在 [L, L+T) 暂存本次各层 K/V。第 j 个新 query 仅能看到位置 0 至 L+j（含自身）。未填充容量和较晚的新 token 均不参与 softmax 归一化。
- 所有层和最终输出成功、返回值所需内存就绪后，一次提交 L+T。参数错误、容量不足、分配或计算失败均不交付 logits，L 及旧前缀内容保持原值。暂存尾部允许留有数据，重试必须覆盖本次将读到的尾部。prefill 失败后仍为空状态，可重新提交整个 prompt。
- 首版按单序列、同步 CPU 执行设计。执行计划之间的权重替换需要新建上下文。跨请求缓存共享、分页、调度和采样位于本接口之外。

## 实现验收

两种模型分别使用 (C, V, H, F) = (3, 5, 4, 8) 和 (5, 7, 6, 11)。每种尺寸用三组序列对照完整 Graph；Graph 的三个公开输出逐元素对照 ONNX ReferenceEvaluator。完整图具有因果掩码，因此同一行可作为中途截断前缀的参考。沿用现有逐元素误差 atol=rtol=1e-5。

1. 对每一条长度为 C 的序列，分别用长度 1 至 C 的 prompt 做 prefill，再逐 token decode 至满容量。每次核对 L、返回形状及对应行 logits。记录或检查实际投影行数，确保一次 decode 仅计算一行新 K/V。
2. 在同一计划上交错推进两个上下文，使用不同 prompt 或续写，分别与对应参考行比较。在一个上下文 reset 或销毁后继续运行另一个。检查之前持有的 logits 仍可读取。
3. 覆盖空 prompt、空状态 decode、重复 prefill、非法 ID、刚好满容量和超容量。验证失败后长度不动，再以有效输入重试，输出与干净上下文一致。
4. 在写入暂存 K/V 后、提交前注入失败，对 prefill 和 decode 分别验证回滚。reset 后用不同 prompt 填入先前的位置，逐行对照参考，检查旧尾部没有参与 attention。

未来与 MiniPrefix 做数值对照时，双方需使用相同权重、位置编码、归一化和 attention 语义。当前通用图的正确性参照为 ONNX ReferenceEvaluator。
