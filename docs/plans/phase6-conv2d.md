# Phase 6 首个交付计划 · CPU Conv2D

首阶段的 [CPU eager 接口](../../include/tinyinfer/ops/conv2d.h) 已实现，覆盖范围见 [Conv2D 单测](../../tests/conv2d_test.cpp)。Graph 已支持原生 `OpType::Conv`。普通 Executor 与 Prepared CPU 共用既有 CPU kernel，常量权重、动态权重和重复绑定输入均有 [Conv → ReLU 独立参考测试](../../tests/graph_conv2d_test.cpp)。第三阶段已接入默认域 opset 17。用 NumPy 和 ONNX 1.16 运行 `python tools/generate_onnx_conv_fixture.py` 可重新生成 [Conv → ReLU 文件](../../tests/fixtures/conv_relu.onnx) 和两组输入的参考值；[文件导入测试](../../tests/onnx_conv_fixture_test.cpp) 逐元素核对两条 CPU 路径的卷积与激活输出。原路线将 Conv、小型 Transformer 和按需引入的低层 IR 列在 [Phase 6](../architecture/roadmap.md#phase-6--transformer-and-compiler-direction)。本文建议先交付一个静态 FP32 算子，验证框架各层如何协同。验收入口是一份带固定权重的 Conv → ReLU ONNX 文件。使用公开加载接口得到 Model，按名称绑定输入，通过 CPU Executor 及 Prepared CPU 执行，两条路径都与独立参考逐元素一致。

## 现有积累与缺口

| 层 | 已有能力 | 本次工作 |
| --- | --- | --- |
| Tensor 与 eager | Tensor 已有 dtype、shape、stride、view。已有 [Gemm 实现](../../src/ops/gemm.cpp) 可参考返回 Tensor 和写入既有输出的接口 | 定义 Conv2D 参数、统一的几何校验和输出尺寸推导，新增直接卷积 CPU kernel |
| Graph | [Operator schema](../../src/ops/operator_schema.cpp) 支持类型化属性和输出推导。Graph 建图时校验并生成输出 Value | 登记 Conv 的 OpType、名称、输入数和属性。建图与 eager 共用尺寸规则 |
| 执行与内存 | [CPU 注册表](../../src/backend/cpu/operator_registry.cpp) 用 prepare_output 获取目标 Tensor。[Prepared CPU](../../src/backend/cpu/execution_plan.cpp) 对普通算子可走注册表 | 注册写入现有输出的 kernel，验证内存规划、重复执行、不同输入及独立 context。沿用普通算子调度 |
| ONNX | [protobuf reader](../../src/model/onnx/protobuf_model_parser.cpp) 已解析 initializer、整型及整型列表属性。[翻译注册表](../../src/model/onnx/operator_registry.cpp) 能按 domain 和 opset 分派 | 增加 Conv 翻译与属性检查，验证真实二进制文件、可选 bias 和具体拒绝原因 |
| 回归与诊断 | 已有[全算子覆盖表](../../tests/operator_coverage_test.cpp)、[真实 Gemm fixture](../../tests/onnx_gemm_fixture_test.cpp)、结构化导入错误及后端能力检查 | 增补 Conv 正反例。importer 和 compatibility 测试用 MaxPool 保留未知算子诊断覆盖 |
| MiniPrefix | 已有真实模型、独立参考、冷暖测量与生命周期回归方法 | 借用验证方法。Conv 的数值参考来自独立卷积实现，未来共享同一 Transformer 计算时再与 MiniPrefix 做数值对照 |

## 首版支持契约

- CPU、静态四维 FP32。输入 X 为 NCHW，权重 W 为 OIHW，计算二维互相关（卷积核不翻转）。可选 bias 为长度等于输出通道数的一维 Tensor。批量和通道维均允许大于一。
- strides 与 dilations 为两个正整数，默认均为 1。pads 按上、左、下、右排列，默认全零，支持非对称零填充。kernel_shape 省略时由 W 推导，给出时必须吻合。第一版支持 group=1，auto_pad 省略或为 NOTSET。
- 输入和输出各维取正值。每一空间维的有效核长为 dilation × (kernel − 1) + 1。输出长为 floor((输入长 + 前填充 + 后填充 − 有效核长) / stride) + 1。先检查乘加溢出及填充后是否容得下有效核，再做除法和分配。拒绝混合 dtype、通道或 bias 不匹配、错误列表长度、负 padding、未知属性及超出范围的模式。
- ONNX 第一版锁定默认域 opset 17，与仓库现有文件样例一致。按仓库的可选输入约定处理 bias，专测常见的两输入编码，并验证或明确拒绝显式空第三输入。更广 opset、group/depthwise、自动 padding、GPU kernel 和融合可独立扩展。

## 按三个可评审 PR 实施

1. **PR 1 · eager CPU 与契约。** 实现 conv2d 和写入预分配输出的 conv2d_out，共用参数校验和输出推导。先用直接循环获得可读基线，按 Tensor 的实际布局读取输入、权重和 bias。验证输出形状、dtype 以及与输入重叠时的行为，遵循仓库已有 out 接口约定。用不对称核固定互相关方向，用手算小例固定 padding 顺序，另测多 batch、多通道、可选 bias、stride、dilation、非连续 view 和非法尺寸。退出条件是 eager 接口独立可用，错误在写输出前报告。
2. **PR 2 · Graph、Executor 与 Prepared CPU。** 登记 schema 和 CPU kernel，把 PR 1 的输出函数接到内存规划，核对所有枚举分派与后端支持表。构建 Conv → ReLU，用相同权重和两组不同输入比较 eager、普通 Executor 和 Prepared CPU。重复使用 context，检查中间缓冲复用、输出未串写、权重既可为图常量也可由图输入绑定。设备严格模式应准确报告不支持 Conv，显式允许整模型 CPU 回退时沿用现有契约。退出条件是这些入口均通过，现有算子的能力与回归测试通过。
3. **PR 3 · ONNX 文件与端到端验收。** 注册翻译，补充[兼容性矩阵](../architecture/onnx_compatibility.md)，更新旧负例。提交可重新生成的小型二进制 fixture、固定输入、期望输出和生成说明。用独立实现如 ONNX ReferenceEvaluator 离线生成 golden，记录版本，普通 C++ 测试直接读取随库数据。覆盖带 bias 的 Conv → ReLU 文件、无 bias 路径，以及不支持的 group、auto_pad、opset 和维度错误。校验导入错误保留节点和算子上下文。退出条件是从文件加载、按名称绑定输入、执行、读取结果整条链路通过，CPU 全量 CTest 通过。

## 数值、性能及后续对照

数值验收先核对 shape，再逐元素比较。对小规模、有界 FP32 输入，建议起始容差为 abs(error) ≤ 1e-5 + 1e-5 × abs(reference)，用独立结果确认适用范围。手算整数样例可逐元素精确比较。避免只用 eager 与 Graph 相等判断通过，两条路径会共享 kernel。

以固定形状记录首个可复现的 CPU 基线，例如批量 1 的单通道 3×3，以及多通道、批量大于一的 3×3。记录硬件、编译选项、输入尺寸、预热与重复次数，将文件加载、plan 创建、首次运行及热运行分别计时。首版验收要求结果正确、测量可复现；后续 im2col + MatMul、SIMD 或融合都使用相同输入和计时范围与直接卷积比较。

Conv 阶段与 MiniPrefix 对照接口和测量方法，例如权重何时准备、中间缓冲由谁持有、warm run 包含哪些工作。卷积延迟和语言模型的 token/s 衡量不同工作量。进入 Transformer 阶段后，可选同一模型层、同一 FP32 权重、输入 token 与位置，先比较逐层输出，再在一致的 prefill/decode 范围内比较延迟和内存。
