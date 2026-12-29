# P10.1 · 分组大小与 LM Head 精度验收

以 [P10](../int8-cpu/README.md) 的 ccb3876 为起点。沿用本机 SmolLM2-135M-Instruct FP32 MPFX 和配套 tokenizer.json。保留原调用的默认行为。若启用 Int8Panel64，省略选项时仍为 128 一组、INT8 LM Head。

```cpp
using namespace tinyinfer::cpu;
Int8Options options;
options.group_size = 64;    // 32、64、128
options.fp32_head = true;   // 仅输出投影切回 FP32 Panel64
auto model = load_mpfx_decoder(path, 256, WeightLayout::Int8Panel64, options);
```

## 口径

- fp32 为 P9.8 的全精度 Panel64，g32、g64、g128 表示各输出通道沿 K 的分组大小。后缀 i8 表示 LM Head 也量化，fp 表示只保留该投影为 FP32，其余投影仍为 INT8。输入嵌入、归一化、激活与 KV 均为 FP32。g128_i8 即 P10。
- 文本取自仓库 [英文 README](../../../README.md)、[中文 MiniPrefix 介绍](../../../miniprefix/README.md) 及 [Python 导出脚本](../../../miniprefix/tools/prepare_model.py)。[原文与提示](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int8-quality/inputs.json) 和 [分词结果](samples.txt) 已冻结。按文档重置上下文，不插入 BOS、EOS 或对话模板。首 token 只作条件，逐位置输入原文前缀，预测下一个实际 token，分别得到 121、159 和 133 个位置。
- 负对数似然用双精度 log-sum-exp 计算。总困惑度为 exp(三篇负对数似然之和 / 413)，按 token 加权。Top-1 一致率以相同历史下的 FP32 首选为参照，不是预测真实标签的准确率。
- 自由生成采用本地模型 chat template，独立贪心选择至 EOS 或 32 个新 token。前四题按参考答案严格匹配，仅忽略大小写、首尾空白和末尾英文句号或感叹号。最后一题检查解释的事实性，不计入精确匹配。原始 token 见 [raw.txt](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int8-quality/raw.txt)，解码结果见 [answers.json](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int8-quality/answers.json)。
- Windows i9-13980HX，MSVC Release、AVX2，单线程、不绑核。用英文原文前 32 个 token 做 prefill，随后固定输入第 33–40 个 token。每种配置预热一次，七轮循环轮换顺序，报告耗时中位数，decode 每轮先取八步平均。配对加速为同轮基线耗时除以候选耗时的中位数。计时排除模型加载、创建上下文、分词、质量打分和文本解码。
- 投影大小取 packed_weight_bytes()，覆盖权重与组缩放系数。总权重另加共享输入嵌入和归一化向量。单位为 MiB，不包含 KV、临时激活、加载峰值、进程开销或基准进程并存的其他配置。

## 结果

| 配置 | 困惑度 ↓ | Top-1 一致率 | prefill ms | decode ms/步 | 对 FP32 加速 | 对 P10 加速 | 投影 MiB | 总权重 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 62.732 | 100.00% | 880.26 | 95.21 | 1.000× | 0.620× | 513.00 | 621.13 |
| g32_i8 | 62.768 | 95.64% | 936.53 | 62.63 | 1.503× | 0.966× | 144.28 | 252.42 |
| g32_fp | 62.718 | 95.64% | 953.66 | 71.69 | 1.300× | 0.831× | 221.91 | 330.04 |
| g64_i8 | 62.620 | 95.16% | 960.49 | 62.66 | 1.557× | 0.970× | 136.27 | 244.40 |
| g64_fp | 62.545 | 96.13% | 883.59 | 68.21 | 1.430× | 0.887× | 215.58 | 323.71 |
| g128_i8 | 62.592 | 93.22% | 915.85 | 58.96 | 1.613× | 1.000× | 132.62 | 240.75 |
| g128_fp | 62.557 | 94.19% | 939.95 | 69.90 | 1.383× | 0.865× | 212.68 | 320.81 |

完整分文档结果见 [summary.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int8-quality/summary.csv)。加速两列均针对 decode。本轮绝对时间与历史报告有明显差异，比较仅使用同轮基线。

- **速度和内存**。保留 P10 的 g128_i8。它的 decode 中位数和权重大小在本轮均最小，代价是相对 FP32 的首选一致率最低，385/413。
- **兼顾首选一致率**。g64_i8 与 P10 相比多用 3.65 MiB，首选相同的位置增加 8 个，decode 配对加速比为 0.970×。g32_i8 还多匹配两个位置，但困惑度并未同步改善。
- **保留 FP32 输出层**。g64_fp 的总困惑度最低，397/413 个位置的首选与 FP32 一致。相对 g64_i8，多用 79.31 MiB，仅多匹配四个位置。三个分组中保留 FP32 输出层均增加约 78–80 MiB，decode 均变慢。该模型的输入嵌入保留原 FP32 矩阵，输出头仍单独预打包，未直接复用同一物理布局。

## 生成质量

七个配置在五道题中逐题生成的 token 序列完全一致。四道短题的严格匹配均为 0/4。检查实际内容后，前两题给出了正确信息，但没有遵守只输出答案的要求。

| 任务 | 所有配置的实际表现 |
|---|---|
| 法国首都 | 完整句中正确给出 Paris，未只输出城市名 |
| 提取出行日期 | 复述原句，包含正确的 Tuesday，未只输出星期 |
| 12 减 5 | 说明要做减法，在 32 token 上限前没有给出 7 |
| 英译法 | 重复英文 Good morning，没有给出法语译文 |
| 冰为什么浮在水面 | 用有浮力解释漂浮，没有指出冰的密度低于液态水 |

这是小样本回归检查。语料只覆盖三段项目文本，生成提示只有五条英文指令。不能从轻微的困惑度下降推断量化提高了通用质量，也不能把输出一致作为准确性证明。未改变默认分组或自动启用混合精度。

## 复现

使用仓库现有的 [Python 依赖](../../../miniprefix/tools/requirements-reference.txt) 和本地 SmolLM2 模型目录。测试程序同时保留七个计划以轮换顺序，实际进程内存高于任一单计划值。脚本会重新读取仓库源文件，在对应提交复现以保持文本一致。仅复测 C++ 可直接使用此目录下的 samples.txt。

```powershell
cmake --build build-decode-native --target tinyinfer_quality_bench
./build-miniprefix-env/Scripts/python.exe benchmarks/quality.py build-miniprefix-models/smollm2-135m-instruct build-decode-native/benchmarks/tinyinfer_quality_bench.exe build-decode-native/p101
```

原生 CPU 测试 63/63 通过，非 AVX2 的增量解码与 MPFX 两项通过。覆盖三种分组的独立标量参考、非整组尾部、非法分组、各层权重大小、重置后重放和共享/独立输出头。
