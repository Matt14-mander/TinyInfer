# P10.6.1 · SmolLM2 分组量化与混合精度

基于 [P10.6](../int4-feasibility/README.md) 的 `70704b3`。从同一份
SmolLM2-135M-Instruct FP32 MPFX 权重直接打包，比较 W8A8 G128 与 12 种 W4A8 配置。
实验只影响显式选择 Int4K4 的模型，保留已有默认值和离线格式。

## 结果

下表配对列为同进程 W8A8 耗时中位数，单位与候选相同，均为 ms/步。加速为配对比值的中位数。
权重和工作集单位为 MiB。RMSE 以 W8A8 为参照，最后一列为首选 token 相同的位置数。
完整精度、小数位、分文档 PPL、吞吐和私有内存见 [summary.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/summary.csv)。

| 配置 | Decode | 配对 W8 | 加速 | 权重 | 工作集 | RMSE | PPL | Top-1 / 195 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W8A8 G128 | 13.37 | — | 1.00× | 240.75 | 258.79 | 0 | 62.67 | 195 |
| G128 | 11.08 | 14.24 | 1.32× | 176.62 | 195.48 | 2.83 | 111.02 | 85 |
| G128 Head | 11.02 | 13.36 | 1.24× | 190.12 | 209.00 | 2.53 | 89.24 | 112 |
| G128 Attn | 10.79 | 13.10 | 1.21× | 189.28 | 207.06 | 2.50 | 101.97 | 94 |
| G128 Both | 10.12 | 11.88 | 1.14× | 202.78 | 220.91 | 2.17 | 82.87 | 123 |
| G64 | 10.76 | 13.31 | 1.23× | 180.27 | 199.06 | 2.68 | 97.82 | 100 |
| G64 Head | 12.55 | 14.47 | 1.17× | 193.77 | 211.83 | 2.41 | 80.77 | 120 |
| G64 Attn | 9.59 | 11.55 | 1.21× | 192.93 | 210.62 | 2.18 | 94.74 | 97 |
| G64 Both | 12.37 | 13.44 | 1.11× | 206.43 | 224.87 | 1.86 | 77.36 | 127 |
| G32 | 11.55 | 13.72 | 1.16× | 188.29 | 206.91 | 1.96 | 80.42 | 114 |
| G32 Head | 10.29 | 11.62 | 1.14× | 201.79 | 219.66 | 1.83 | 73.77 | 120 |
| G32 Attn | 13.26 | 13.94 | 1.06× | 200.95 | 219.62 | 1.79 | 76.40 | 119 |
| G32 Both | 13.69 | 13.80 | 1.01× | 214.45 | 232.15 | 1.65 | 70.10 | 133 |

**选择建议**

- 全 INT4 从 G128 缩小到 G32，多用 11.67 MiB，PPL 从 111.02 降至 80.42。
  G128 的 195 个位置与 P10.6 已记录的首选 token 全部吻合。
- Head 表示输出头采用 INT8，Attn 表示四个注意力投影采用 INT8。两者分别多用 13.50、
  12.66 MiB。三个分组中 Head 对 PPL 的改善都大于 Attn，但 Attn 的 logits RMSE 更低。
  关注真实目标 token 的概率时，建议先试 G32 Head。
- G32 Head 比 W8A8 节省 38.96 MiB 权重，PPL 高约 17.7%。[独立复测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/g32-head-repeat.csv)
  中，配对 W8A8 为 10.70 ms/步，候选为 9.76 ms/步，配对加速中位数 1.085×。
  两轮各有 5/6 对提速，逐位置误差、负对数似然和生成 token 文件内容一致。
  复测独立于上表，未混入首轮汇总。
- Both 同时保留两处 INT8。G32 Both 在所有 INT4 候选中 PPL 和 RMSE 最低，
  但配对提速只有约 1%，无法确认有稳定的速度优势。其 PPL 仍比 W8A8 高约 11.9%，
  首选一致率 68.2%。保留 W8A8 作为质量参照，暂不自动切换精度。

### 自由生成

13 种配置的四道短题严格匹配均为 0/4。W8A8 给出正确的 Paris 和 Tuesday，
但都用了完整句。G32 Head 与 G32 Both 在这两题也给出相同的完整句。不能把严格匹配零分解读为
没有提取到任何正确信息，也不能由相同的分数推断生成质量相同。

- 英译法题中，G64 Both 在解释句中给出了正确的 Bonjour。G32 Both 使用了表示晚间问候的
  Bonsoir。G32 Head 则反复输出英文。W8A8 只复述了原文。
- 冰浮在水面一题，G128 全 INT4 陷入重复，G32 Attn 将密度关系说反。
  G32 Both 明确指出冰的密度低于水。W8A8 提到了浮力，未说明密度差。
- 以上是固定提示、单次贪心输出和有限长度下的观察。完整答案见 [answers.json](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/answers.json)。

## 调用方式

```cpp
using namespace tinyinfer::cpu;
Int4Overrides mixed;
mixed.int8_head = true;
mixed.int8_attention = true;
auto model = load_mpfx_decoder("model.mpf", 256, WeightLayout::Int4K4, {64, false}, mixed);
auto ctx = model.plan.create_context();
```

FFN 的 Up、Gate、Down 始终使用 INT4。两个开关默认关闭，可以独立选择。
Attention 开关只保留 Q、K、V、O 投影的 INT8 权重。LM Head 开关只作用于输出投影，
不能与 FP32 Head 同时启用。所有量化矩阵在计划构建时完成 K4 打包。
输入嵌入、归一化和 KV 保留 FP32。每种配置内的 INT4、INT8 投影和动态 A8 激活共用分组大小。
因此跨组比较包含激活分组的影响，同组对照才能单独观察权重精度的影响。

## 实验口径

Windows、i9-13980HX、MSVC Release、AVX-VNNI。16 线程 Hybrid 池，不绑核，
自适应自旋上限 40 µs，联合派发，Q/K/V/O/Up/Gate/Down/Head 请求线程数为 6/1/1/6/9/9/9/16。
使用 [P10.1 的冻结文本和对话提示](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int8-quality/inputs.json) 及[分词结果](../int8-quality/samples.txt)。

- [内存](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/memory.csv) 每个配置独立进程，容量 256，预热 32+64 后采样一次，
  此时未加载配对参考模型。模型字节等于打包矩阵、缩放系数、嵌入和归一化向量之和。
  Windows 工作集还含 KV、运行时等。峰值包含加载及权重量化的临时分配。
- [Decode](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/decode.csv) 每个候选单独与同进程 W8A8 配对。英文、中文、Python
  各先预热两种配置一次，再交换顺序测两对。Prefill 32 token 后强制输入 64 个原文 token。
  只计 Decode，每步完整 logits 和本配置预热结果逐位比较。报告六轮均值的中位数，
  加速取六组同轮 W8A8 耗时除以候选耗时的中位数。W8A8 总行汇集 72 次基线，
  不能用该行除以不同进程中的候选耗时替代配对结果。
- [逐位置误差](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/logits.csv) 对比同一上下文下两种精度的全部 49,152 个输出，
  包括每段 Prefill 末位和 64 次 Decode，共 195 个位置。RMSE 对全部元素的平方误差先求均值，
  余弦取逐位置均值。Top-1 一致率描述与 W8A8 的首选 token 重合程度。
- [逐位置损失](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/loss.csv) 独立重置三段文本，第一枚 token 只作条件，逐步预测下一枚真实 token。
  双精度 log-sum-exp，合计 121+159+133=413 个目标，PPL 为平均负对数似然的指数。
  分析脚本还核对了两种前缀输入方式在重叠的 195 个位置上首选 token 一致。
- [自由生成](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/answers.json) 使用本地模型对话模板的冻结输入，每个配置独立贪心生成，
  遇 EOS 或达到 32 个新 token 停止。[原始 token](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-quality/chat.csv) 按本地 tokenizer 解码。
  四道短题沿用 P10.1 的严格答案匹配，只忽略大小写、首尾空白及末尾英文句号和感叹号。
  第五题人工检查冰浮在水面的解释。样本量有限，不能据此推断通用生成能力。

## 复现

在仓库根目录的开发者 PowerShell 中使用已配置的 Release 构建和安装了 tokenizers 的 Python 环境。
省略 `--exe` 并将输出目录换成本目录，可直接从五份原始 CSV 重建汇总和生成文本。

```powershell
cmake --build build-decode-native --target tinyinfer_int4_bench
./build-miniprefix-env/Scripts/python.exe benchmarks/int4_quality.py build-miniprefix-models/smollm2-135m-instruct build-decode-native/int4-quality --exe build-decode-native/benchmarks/tinyinfer_int4_bench.exe
```
