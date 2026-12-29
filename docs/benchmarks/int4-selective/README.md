# P10.6.2 · 逐层量化敏感度与固定预算选层

基于 [P10.6.1](../int4-quality/README.md) 的 `20f9633`。模型为 SmolLM2-135M-Instruct。
固定上限取上一阶段 G32 + INT8 LM Head 的 **98,205,696 字节打包矩阵**（93.65625 MiB），
包含分组缩放系数。加上共同的 FP32 输入嵌入和归一化向量，权重上限为 201.79 MiB。
预算约束针对最终计划的权重，不限制加载时的临时内存、KV、线程池或进程工作集。

## 如何测量敏感度

使用 [8 条独立校准前缀](calibration.txt)，涵盖英语、中文和代码，固定[分词结果](tokens.txt)。
不使用验收文本、标签或聊天提示选层。分别建立同组大小的全 W8A8 和全 W4A8 计划。
以 W8A8 为起点，每次仅将一个投影、一个整层的七个投影或 LM Head 换成 W4A8。
对每条前缀单独 Prefill，比较末位全部 49,152 个 logits，记录均方根误差及
KL(P8 ∥ P扰动)，使用自然对数和温度 1。每次干预后还原矩阵，全部结束后重放参考，
检查输出是否恢复。每组 30 × 7 + 30 + 1 = 241 次干预，合计 1,928 个样本。

选层分数为八条前缀的平均 KL。成本为实际打包矩阵从 INT4 切换到 INT8 的字节增量。
每个矩阵只能选一次，用 0/1 背包在预算内最大化分数之和。整层干预只用于分析，
不重复计入选层。分数衡量孤立量化造成的偏移，无法直接预测多个矩阵同时恢复后的
净收益。所有判断还需检查独立验收结果。

### G64 校准

层号从 0 开始。单独降精度时，影响最大的五层为 9、29、2、0、1，平均 KL
分别为 0.0783、0.0644、0.0610、0.0601、0.0600。最敏感的三个层内矩阵均为 Down，
分布在第 2、29、9 层。单独降低 LM Head 精度的平均 KL 为 0.1934，恢复需 13.50 MiB。

| 投影 | 30 层平均 KL | 平均 KL / MiB | 自由选择数 | 先保留输出头的选择数 |
|---|---:|---:|---:|---:|
| Q | 0.00526 | 0.0333 | 24 | 5 |
| K | 0.00533 | 0.1010 | 30 | 27 |
| V | 0.00894 | 0.1696 | 30 | 30 |
| O | 0.00636 | 0.0402 | 28 | 8 |
| Up | 0.00938 | 0.0222 | 9 | 3 |
| Gate | 0.00717 | 0.0170 | 5 | 0 |
| Down | 0.01229 | 0.0291 | 10 | 4 |

GQA 的 K/V 输出宽度只有 Q 的三分之一，恢复一个 K 或 V 只需 54 KiB。
恢复 Q/O 需 162 KiB，FFN 单个投影需 432 KiB。自由选择方案恢复 136 个层内矩阵，
未选择输出头。优先保留输出头的方案再恢复 77 个层内矩阵，两者恰好用满预算。
详见 [逐次干预](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/probe.csv)、[矩阵与整层分数](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/sensitivity.csv)、[按投影汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/projections.csv)。

### G32 校准

[最敏感的五层](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/g32/sensitivity.csv) 为 29、1、2、9、0，平均 KL 分别为
0.0644、0.0512、0.0409、0.0301、0.0265。与 G64 的前五层相同，排序不同。
[按投影统计](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/g32/projections.csv) 仍是 Down 平均影响最大，V 和 K 每 MiB 收益最高。
G32 比 G64 多用 8.015625 MiB 存储缩放系数，剩余预算刚好能恢复输出头。
若允许自由选择，[求解结果](g32/selected.plan) 将这 13.5 MiB 用于恢复
18 Q、30 K、30 V、18 O、4 Up、1 Gate 和 6 Down，保留 INT4 输出头。

## 接入

```cpp
using namespace tinyinfer::cpu;
Int4Overrides mixed;
mixed.int8_head = true;
mixed.int8_layers.resize(30);
mixed.int8_layers[2][static_cast<std::size_t>(Projection::Down)] = true;
mixed.max_packed_bytes = 98205696;
auto model = load_mpfx_decoder("model.mpf", 256, WeightLayout::Int4K4, {64, false}, mixed);
```

示例只恢复一个层内投影。完整选择见 [selected.plan](selected.plan) 与
[pinned.plan](pinned.plan)。首行依次是组大小、层数、打包字节上限和 INT8 输出头开关，
其余各行为层号与投影编号（Q、K、V、O、Up、Gate、Down 对应 0–6）。
空掩码沿用旧行为，非空时须覆盖所有层，与全局 INT8 Attention 取并集。构建结束后校验
实际字节数，超限则不返回计划。校准阶段需要两份不同精度的权重，推理只保留最终计划。

## 验收方法

沿用 [P10.6.1 冻结输入和计时口径](../int4-quality/README.md)。Windows、i9-13980HX、
MSVC Release、AVX-VNNI、16 线程 Hybrid、40 µs 自适应等待、联合派发。验收参考统一为
W8A8 G128，与同组校准参考分开。每种候选独立进程，先测单模型内存与质量，再加载
W8A8 参考。三篇文本分别预热后交换顺序，各测两对，32 token Prefill 后固定输入原文
64 步。每轮校验完整 logits 与本配置预热结果逐位相同。配对加速取六组同轮基线耗时
除以候选耗时的中位数。机器速度随轮次变化，跨进程比较优先看配对比值。

误差覆盖三篇文本的 195 个位置。[逐位置 logits 误差](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/logits.csv) 与
[逐位置损失](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/loss.csv) 的重叠位置须有相同首选 token。PPL 对 413 个真实预测目标
取平均负对数似然后再求指数。另用五道独立聊天提示贪心生成最多 32 个 token，
包含四道严格匹配短题和一道解释题。样本有限，无法推出通用任务准确率。

## 结果

下表来自 [G64 验收](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/summary.csv) 和 [G32 验收](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/g32/summary.csv)。权重和单模型
工作集单位为 MiB。Top-1 为与 W8A8 在相同输入上的首选 token 一致数，并非答题正确数。

| 方案 | 权重 | 工作集 | MAE | RMSE | Top-1 / 195 | PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| W8A8 G128 | 240.75 | 259.14 | 0 | 0 | 195 | 62.67 |
| G64 全 INT4 | 180.27 | 198.51 | 2.104 | 2.683 | 100 | 97.82 |
| G64 恢复输出头 | 193.77 | 212.59 | 1.894 | 2.412 | 120 | 80.77 |
| G32 全 INT4 | 188.29 | 205.98 | 1.519 | 1.957 | 114 | 80.42 |
| G32 恢复输出头 | 201.79 | 219.48 | 1.416 | 1.831 | 120 | **73.77** |
| G32 自选 107 个 | 201.79 | 220.43 | 1.189 | **1.557** | 132 | 74.22 |
| G64 自选 136 个 | 201.79 | 220.44 | 1.450 | 1.829 | 111 | 82.70 |
| G64 恢复输出头及 77 个 | 201.79 | 219.64 | 1.369 | 1.822 | **140** | 75.10 |

相同预算下，G32 自选比仅恢复输出头降低 RMSE 15.0%，最大绝对误差从 17.58
降至 11.62。但英文 PPL 从 152.73 升至 165.82，抵消了中文和 Python 的改善。
G64 自选漏掉输出头，PPL 甚至高于只恢复输出头。把输出头设为必选项后，
PPL 从 82.70 降至 75.10。单矩阵 KL 之和未能充分反映输出头对联合量化的影响。

### 同进程 Decode

为减少不同进程间的速度漂移，另将四份计划同时驻留，按每篇文本四轮循环换序，
使每种方案在各顺位出现一次。见 [48 次计时](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/finalists.csv) 和 [配对结果](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/timing.csv)。
ms/token 取 12 次中位数，吞吐取其倒数。加速取逐轮比值的中位数，不能由两列中位数直接相除。
多模型同时驻留只用于计时，内存取上表独立进程测量值。

| 方案 | ms/token | token/s | 相对 W8A8 | 相对 G32 恢复输出头 | 快于 G32 恢复输出头 |
|---|---:|---:|---:|---:|---:|
| W8A8 | 14.091 | 70.97 | 1.000× | 0.935× | 1/12 |
| G32 恢复输出头 | 12.945 | 77.25 | 1.069× | 1.000× | — |
| G32 自选 | 12.763 | 78.35 | 1.081× | 0.993× | 5/12 |
| G64 恢复输出头及 77 个 | 12.405 | 80.61 | 1.130× | 1.051× | 9/12 |

G32 自选未表现出稳定加速。G64 保留输出头并选层在本轮速度和 Top-1 上占优，
相对 W8A8 节省权重 38.96 MiB（16.2%），但 PPL 仍高 12.42。
若优先降低 PPL，继续采用 P10.6.1 的 G32 恢复输出头方案。本次未更改运行时默认值。

### 贪心生成

[G64 原文](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/answers.json) 与 [G32 原文](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/g32/answers.json) 中，包括 W8A8 在内的所有方案
严格匹配均为 0/4。完整句子也会被单词匹配判错。人工检查发现 G64 恢复输出头及 77 个
投影的回答包含 Paris、Tuesday、12 − 5 = 7 和 Bonjour，但解释冰浮在水面时未说清相对密度。
G32 自选能给出 Paris 和 Tuesday，算术题在长度上限内未给出结果，翻译答成了
“Au mardi, monsieur”。G32 仅恢复输出头和 W8A8 也未完成算术题，翻译重复英语原文。
这组样例能暴露退化和格式问题，尚不足以决定通用生成质量排名。

## 复现

在已配置的 Release 构建目录和包含 tokenizers 的 Python 环境下，从仓库根目录运行。
另建输出目录避免覆盖已记录的数据。省略 `--exe` 可用现有数据重新校验计划和汇总。
要试验其他预算，在新目录放入 probe.csv 和 tokens.txt，使用 `--plan-only --cap 字节数`。

```powershell
cmake --build build-decode-native --target tinyinfer_int4_probe tinyinfer_int4_bench
$src='docs/benchmarks/int4-selective'
$d='build-decode-native/selection'
$model='build-miniprefix-models/smollm2-135m-instruct'
$py='./build-miniprefix-env/Scripts/python.exe'
$exe='build-decode-native/benchmarks/tinyinfer_int4_bench.exe'
foreach ($g in 64,32) {
    $out=if ($g -eq 64) { $d } else { "$d/g32" }
    New-Item -ItemType Directory -Force $out
    Copy-Item "$src/tokens.txt" "$out/tokens.txt"
    & build-decode-native/benchmarks/tinyinfer_int4_probe.exe "$model/model.mpf" "$out/tokens.txt" $g | Set-Content "$out/probe.csv" -Encoding ascii
    if ($LASTEXITCODE) {throw 'probe failed'}
    & $py -B benchmarks/int4_selective.py $model $out --exe $exe
    if ($LASTEXITCODE) {throw 'evaluation failed'}
}
& $exe "$model/model.mpf" docs/benchmarks/int8-quality/samples.txt finalists "$d/g32/selected.plan" "$d/pinned.plan" | Set-Content "$d/finalists.csv" -Encoding ascii
if ($LASTEXITCODE) {throw 'timing failed'}
& $py -B benchmarks/int4_selective.py $model $d
& $py -B benchmarks/test_int4_selective.py
```
