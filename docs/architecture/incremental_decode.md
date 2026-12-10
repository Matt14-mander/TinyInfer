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

计划从上述固定架构的图中按名称读取权重，校验形状和 FP32 类型，保存私有快照并打包投影矩阵。embedding 的 [V, H] 给出词表大小与隐藏宽度，position 的 [C, H] 给出容量，up_weight 的 [H, F] 给出前馈宽度。计划校验其余投影的对应维度，上述单头入口的 attention 分数乘以 1/√H，K 和 V 各使用一份 [C,H] 缓冲。prefill 按输入顺序暂存各行，仅对最后一行计算词表投影。可用 `projected_rows()` 观测累计实际 K/V 投影行数（含失败尝试）。可选 allocator 控制上下文 KV、工作区和返回的 logits 分配。测试通过在返回值分配时注入失败来覆盖提交前回滚。

## 分块预填充

`plan.create_context()` 默认每块最多 32 个 token。用 `plan.create_context(tinyinfer::default_allocator(), 8)` 可指定块大小。块大小必须为正，实际行数上限 B 为块大小和容量 C 的较小值。设为 1 可以运行逐 token 基线。

单次 prefill 先校验全部输入，再按顺序处理各块。每块逐层批量投影 Q/K/V、输出和 FFN，直接将新 KV 写到各层对应行。块内第 r 行只读前 start+r+1 个位置，RoPE 从块起点 start 开始。尾块只使用有效行。所有块共享一次提交，最终归一化和词表投影只处理最后一行。decode 仍只处理一行。

上下文预分配四份 [B,H] 隐藏状态、两份 [B,F] FFN 缓冲和两份长度 C 的 attention 缓冲，共 `4 × (B × (4H + 2F) + 2C)` 字节。各头、各行串行复用 attention 缓冲。reset 保留工作区。每次成功调用只向上下文分配器请求一次独立的 logits 存储。详见[增量解码基线](../benchmarks/cpu-incremental-decode.md)。

## 多头和多层权重

```cpp
tinyinfer::cpu::DecoderPlan stacked(weights, tinyinfer::cpu::DecoderConfig{3, 2});
auto ctx = stacked.create_context(); // 3 个头、2 层
auto logits = ctx.prefill({1, 6, 3});
auto next = ctx.decode(0); // length() == 4, projected_rows() == 8
```

无配置构造函数沿用原有单层权重名和共享 norm_scale。显式配置使用下表中的 FP32 常量，即使传入 {1, 1} 也按新格式读取。配置指定执行的层数，额外常量不参与执行。两种入口都按名称加载参数，不解析任意图拓扑。

| 名称 | 形状 |
| --- | --- |
| embedding、position、lm_head | [V,H]、[C,H]、[H,V] |
| final_norm_scale | [H] |
| layers.i.attention_norm_scale、layers.i.ffn_norm_scale | [H] |
| layers.i.query_weight、layers.i.out_weight | [H,H] |
| layers.i.key_weight、layers.i.value_weight | [H,K] |
| layers.i.up_weight、layers.i.down_weight | [H,F]、[F,H] |

层号从 0 开始。层数和头数均须为正，所有层共享宽度 H、F。H 必须能被头数整除。每层按连续列切出宽度 D=H/heads 的头，以 1/√D 缩放点积，在当前可见前缀内独立执行 softmax。拼接各头后进行输出投影和残差相加，再执行预归一化 ReLU FFN 与残差相加。最后一层之后执行 final norm。

## Llama 执行计划

```cpp
auto plan = tinyinfer::cpu::DecoderPlan::llama(
    weights, tinyinfer::cpu::DecoderConfig{8, 2, 2},
    tinyinfer::cpu::LlamaOptions{2048, 1e-5f, 10000.f});
auto sequence = plan.create_context();
auto first = sequence.prefill({1, 6, 3});
auto next = sequence.decode(0);
```

这里的 weights 是提供 FP32 常量的 Graph。沿用上表的显式分层权重名和矩阵方向，省去 position 表，每层增加 layers.i.gate_weight [H,F]，要求显式提供 lm_head [H,V]。LlamaOptions 依次指定正整数容量 C、有限正数 RMS epsilon 和大于 1 的有限 RoPE theta。每头宽度 D 必须为偶数。此入口不负责解析外部模型文件。

输入直接取 token 的 embedding。每层在注意力和 FFN 前使用 RMSNorm。Q 和新 K 按逻辑位置进行前后半区配对旋转，V 保持原值，历史 K 不重复旋转。FFN 使用 SiLU(gate) × up 后接 down 投影，复用原激活缓冲区。最后使用 RMSNorm 和 lm_head 输出 logits。工作区和 KV 大小与相同维度的普通配置一致。

测试以完整序列为参考，展开 KV 头并通过相对旋转 R(j−t) 计算位置 t 的 Query 与位置 j 的 Key 的点积。逐位置比较所有 prompt 切分的 logits，覆盖 MHA、GQA、MQA、非默认 theta 和 epsilon、失败后重试及 reset。

## 加载 MPFX0001 权重

TinyInfer 和 MiniPrefix 共用 `tinyinfer::mpfx::ModelWeights::load` 读取本地 FP32 文件。CPU 入口将已验证的权重移动到临时 Graph，按层映射投影和归一化参数，返回持有独立权重的计划。MPFX 投影已按 [输入, 输出] 排列。仅在 tied 模式下从 embedding 的转置视图打包 LM Head，该打包副本仍占用内存。

```cpp
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

auto model = tinyinfer::cpu::load_mpfx_decoder("model.mpf", 512);
auto ctx = model.plan.create_context();
auto logits = ctx.prefill({1, 123, 456});
auto next = ctx.decode(198);
```

容量参数可省略，默认使用文件的上下文上限。显式容量须在 [1, model.config.context] 内，只限制计划的 KV 和工作区，返回的 config 保留文件元数据。调用方提供 token ID，并负责分词、采样和 EOS 判断。

启用 TINYINFER_BUILD_EXAMPLES 后可用以下命令复现。示例从命令行读取 token ID，贪心生成最多 8 个 token，遇到 EOS 或上下文耗尽时停止。

```sh
cmake --build build-decode-native --target tinyinfer_mpfx_decode
./build-decode-native/examples/tinyinfer_mpfx_decode build-miniprefix-models/smollm2-135m-instruct/model.mpf 1 123 456
```

本机 SmolLM2-135M-Instruct（revision 12fd25f77366fa6b3b4b768ec3050bf629380bac）的 30 层、49152 词表、8192 上下文模型输出 `198 198 712 216 33 30 6682 198`。该记录验证加载和生成链路，完整 logits 对照见[双引擎 CPU 基线](../benchmarks/mpfx-cpu/README.md)。自动测试使用小型合成文件，无需下载模型。

## GQA 与紧凑 KV

`DecoderConfig{8, 2, 2}` 指定 8 个 Query 头、2 层和 2 个 KV 头。省略第三项时 KV 头数等于 Query 头数（MHA），设为 1 时为 MQA。KV 头数必须为正且整除 Query 头数。权重必须匹配配置，不能仅修改头数来压缩已有 MHA 模型。

每层将 K 和 V 直接投影到两份 [C,K] 缓冲，K = kv_heads × D。每行按 KV 头连续排列。上例中 Query 头 0–3 读取 KV 头 0，4–7 读取 KV 头 1。各组复用对应列的视图，不展开历史 KV。每个 Query 头仍独立计算 softmax，并将输出写入原来的 H 维拼接位置。

FP32 KV 合计占用 8 × layers × C × K 字节。运行 `tinyinfer_incremental_bench --gqa` 可对照 8、4、2、1 个 KV 头。H=128、2 层、8 个 Query 头、256 个前缀 token 加 8 个解码位置时，KV 依次为 528、264、132、66 KiB。默认 32 行工作区均为 198720 字节，单行工作区为 8256 字节。基准通过上下文分配器核对 KV 和工作区总量，未计入共享权重与布局元数据。

各头串行执行，各层复用同一工作区。所有层共用提交长度，projected_rows() 按层累计，每个成功的 token 增加 layers 行。测试用完整因果矩阵逐层计算参考值，覆盖单层多头、多层单头和多层多头，以及每头宽度为 1 的边界。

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

- 每层缓存已做 key/value 投影的向量。单头模型的 K、V 各为 [C, H]。调用入口只允许读取已提交区间 [0, L)。普通入口按位置查表，Llama 入口使用 RoPE，重置后均从逻辑位置 0 重新开始。
- 一次输入 T 个 token 时，先检查 ID 和 T ≤ C − L，再在 [L, L+T) 暂存本次各层 K/V。第 j 个新 query 仅能看到位置 0 至 L+j（含自身）。未填充容量和较晚的新 token 均不参与 softmax 归一化。
- 所有层和最终输出成功、返回值所需内存就绪后，一次提交 L+T。参数错误、容量不足、分配或计算失败均不交付 logits，L 及旧前缀内容保持原值。暂存尾部允许留有数据，重试必须覆盖本次将读到的尾部。prefill 失败后仍为空状态，可重新提交整个 prompt。
- 首版按单序列、同步 CPU 执行设计。执行计划之间的权重替换需要新建上下文。跨请求缓存共享、分页、调度和采样位于本接口之外。

## 实现验收

两种模型分别使用 (C, V, H, F) = (3, 5, 4, 8) 和 (5, 7, 6, 11)。每种尺寸用三组序列对照完整 Graph；Graph 的三个公开输出逐元素对照 ONNX ReferenceEvaluator。完整图具有因果掩码，因此同一行可作为中途截断前缀的参考。沿用现有逐元素误差 atol=rtol=1e-5。

1. 对每一条长度为 C 的序列，分别用长度 1 至 C 的 prompt 做 prefill，再逐 token decode 至满容量。每次核对 L、返回形状及对应行 logits。记录或检查实际投影行数，确保一次 decode 仅计算一行新 K/V。
2. 在同一计划上交错推进两个上下文，使用不同 prompt 或续写，分别与对应参考行比较。在一个上下文 reset 或销毁后继续运行另一个。检查之前持有的 logits 仍可读取。
3. 覆盖空 prompt、空状态 decode、重复 prefill、非法 ID、刚好满容量和超容量。验证失败后长度不动，再以有效输入重试，输出与干净上下文一致。
4. 在写入暂存 K/V 后、提交前注入失败，对 prefill 和 decode 分别验证回滚。reset 后用不同 prompt 填入先前的位置，逐行对照参考，检查旧尾部没有参与 attention。

Llama 与 MiniPrefix 的对照使用相同权重、位置编码、归一化和 attention 语义。当前通用图的正确性参照为 ONNX ReferenceEvaluator。
