# P10.6.4 · 用真实下一词损失选择混合精度权重

本轮在 [P10.6.3](../int4-joint/README.md) 的 `75b5af5` 上比较两个选层目标。
模型为 SmolLM2-135M-Instruct，固定 G64 W4A8 和 INT8 输出头，推理默认值不变。

## 选择方法

固定[上一阶段迭代搜索产生的掩码](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/trace.csv)，先重放检查候选生成过程。
按恰好用满各档预算的配置分别选优，低、中、高档各有 11、8、8 个。
另测只恢复输出头和全恢复作为校验。这样两个目标使用相同候选、字节上限、
校准样本和分组。候选本身源自上一阶段的 KL 搜索，覆盖范围有限。
本轮评估已有候选的重新排序，不保证对所有逐层精度组合最优。

[32 条新增校准文本](calibration.txt) 包括 16 条英文、8 条中文和 8 条代码或 SQL。
每条先整体分词，从下标 ⌊n/3⌋、⌊2n/3⌋ 和 n−1 取真实 token，共 96 个目标。
[每行输入](targets.txt) 的最后一项是标签，原生探针在 Prefill 前将其移除。
各前缀单独重置，按目标等权平均，使用自然对数。对于上下文 x 和真实目标 y，
用同组 W8A8 的分布 p 与候选分布 q 计算

```text
KL  = mean(sum_v p(v|x) * log(p(v|x)/q(v|x)))
NLL = mean(-log q(y|x))
J   = (1 - w) * KL + w * NLL
```

固定 w = 0 为纯 KL 对照，w = 0.5 为联合目标。两者都重新在这 96 个目标上选层，
不直接套用旧校准集的最优解。分区函数用减去最大值后的 log-sum-exp 计算。
[完整分数](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/scores.csv) 支持离线重算选择，[方案](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/plans.csv) 和
[计时映射](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/measurements.csv) 记录重复方案的复用关系。

| 打包预算（字节） | 目标 | 恢复层内投影数 | KL | NLL | 等权 J |
|---:|---|---:|---:|---:|---:|
| 94,003,200 | KL | 34 | 0.25593 | 2.12219 | 1.18906 |
| 94,003,200 | 联合 | 34 | 0.26130 | 2.11293 | 1.18711 |
| 98,205,696 | KL | 81 | 0.18113 | 2.00295 | 1.09204 |
| 98,205,696 | 联合 | 72 | 0.18337 | 1.97910 | 1.08124 |
| 106,610,688 | 两者相同 | 104 | 0.13641 | 1.92141 | 1.02891 |

权重预算含缩放系数。模型总权重还包含约 108.13 MiB 的 FP32 输入嵌入与归一化参数。
构建和测量均校验实际打包字节数，预算不约束模型加载峰值、KV 和其他运行时内存。

## 独立验收

- [全部输入](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/inputs.json) 保留上一阶段的 9 篇文本和 15 道生成题，
  [新增](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/extra.json) 6 篇英文、中文和代码文本及 12 道生成题。检查 96 个校准上下文
  均未作为连续 token 片段出现在验收输入中。所有选层指标都在验收前冻结。
- 每篇重置，从第二个 token 起对原文做完整 teacher forcing。[损失](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/loss.csv)
  共 1,801 个预测目标，新增子集 662 个。取 token 平均 NLL 的指数作为 PPL。
  不同语料组成下的 PPL 不能与上一阶段汇总值直接比较。
- [逐位置误差](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/logits.csv) 对照 W8A8 G128，保留 P10.6.3 口径。每篇 Prefill 32 token，
  随后按原文 Decode 64 步，含 Prefill 末位共 975 个位置，覆盖完整 49,152 维词表。
  核对重叠位置的 Top-1 与独立损失路径一致。Top-1 表示与参考模型首选 token 的一致率。
- Windows、i9-13980HX、MSVC Release、AVX-VNNI、16 线程 Hybrid、自适应等待 40 µs，
  联合派发，Decode 线程组 6/1/1/6/9/9/9/16。候选单独进程预热后先记录
  [单模型内存](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/memory.csv)，再加载 W8A8 参考。各篇交换顺序测两轮，
  [30 对计时](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/decode.csv) 只计 Decode，逐轮检查与本配置预热输出逐位相同。
  毫秒取中位数，吞吐取其倒数，加速倍数取每对参考耗时除以候选耗时的中位数。
  W8A8 汇总使用所有配对参考。候选之间没有直接配对，不能据此确认小幅速度差。
- [贪心生成](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/answers.json) 每题独立，遇 EOS 或满 32 token 停止。22 道短题与
  5 道开放题。短题严格匹配忽略大小写、首尾空白及末尾句点和感叹号。
  [答案出现次数](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/held_out.csv) 仅按词边界统计，可能包含复述或否定。
  [重复率](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/generation.csv) 逐题去掉 EOS，统计连续四个 token 的片段中重复出现的比例，
  每个片段首次出现不计重复，不跨题拼接。

## 质量结果

[逐配置汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/summary.csv) 记录了所有测量值。以下工作集仅含单模型进程，单位 MiB。

| 方案 | 总权重 | 工作集 | MAE | RMSE | 峰值误差 | Top-1 / 975 | PPL | 新增六篇 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W8A8 G128 | 240.75 | 257.95 | 0 | 0 | 0 | 975 | 16.046 | 12.129 |
| 低 · KL | 197.78 | 215.82 | 1.565 | 2.132 | 20.09 | 695 | 19.371 | 14.801 |
| 低 · 联合 | 197.78 | 215.83 | 1.582 | 2.159 | 21.59 | 710 | 19.307 | 14.784 |
| 中 · KL | 201.79 | 219.67 | 1.506 | 2.024 | 19.98 | 733 | 18.482 | 13.813 |
| 中 · 联合 | 201.79 | 219.66 | 1.420 | 1.945 | 19.46 | 747 | 18.204 | 13.614 |
| 高 · 两者相同 | 209.81 | 228.08 | 1.223 | 1.642 | 15.50 | 748 | 17.658 | 13.190 |

低档加入 NLL 后 PPL 降低 0.33%，RMSE 上升 1.27%。中档 PPL 降低 1.50%，
RMSE 降低 3.91%，新增六篇 PPL 降低 1.44%。高档两种目标选择同一套 104 个投影，
只测一遍。该配置的 PPL 在混合精度候选中最低，仍比 W8A8 高 10.05%。

[逐篇对照](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/paired_losses.csv) 按联合方案减纯 KL 计算平均 NLL 差。
低档有 8/15 篇改善，中档有 9/15 篇改善。逐次剔除任意一篇，再在其余 14 篇上
计算联合与纯 KL 的 PPL 比，低档范围为 0.9942–0.9994，中档为 0.9822–0.9879。
变化方向不依赖某一篇文档，但这不能代替更大样本的独立验证。

### 生成质量

| 方案 | 答案出现 / 22 | EOS 结束 / 27 | 平均输出 token | 四元组重复率 |
|---|---:|---:|---:|---:|
| W8A8 | 15 | 22 | 16.78 | 1.34% |
| 低 · KL | 14 | 18 | 20.48 | 9.96% |
| 低 · 联合 | 12 | 19 | 19.63 | 5.35% |
| 中 · KL | 11 | 22 | 17.15 | 1.57% |
| 中 · 联合 | 10 | 21 | 17.52 | 2.30% |
| 高 · 两者相同 | 10 | 20 | 17.70 | 5.04% |

所有方案严格匹配均为 0/22。低档两种方案都能用完整句子回答意大利首都是 Rome，
但均把 3 + 5 答成 7。低档联合方案的德语翻译给出了 Wasser，减少了纯 KL 输出中的
反复用词。中档纯 KL 能翻译出 Bonjour，联合方案误称 Good morning 本身是法语。
Python 索引题的错误回答也可能因复述输入数组包含 7 而被计为答案出现。
因此不能把答案出现次数当作答题准确率，也没有证据说明等权目标稳定提高了生成质量。

## 同进程 Decode 复测

独立进程的配对 W8A8 耗时中位数在 11.14–18.60 ms/token 之间波动。
为降低频率和机器负载变化对横向比较的影响，最终速度取自[同进程计时](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/timing.csv)。
同时驻留六套配置，使用原始英文、中文和 Python 三篇冻结输入，各预热一轮，
每篇循环换序六轮，每种配置在各顺位恰好出现一次。共 [108 次计时](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/rotate.csv)，
每次 32 token Prefill 后测 64 步 Decode。结果逐位对照本配置预热输出。
该测试仅比较速度，内存仍取独立进程的数据。

| 方案 | ms/token | token/s | 相对 W8A8 配对加速 | 快于 W8A8 |
|---|---:|---:|---:|---:|
| W8A8 | 10.942 | 91.39 | 1.000× | — |
| 低 · KL | 9.138 | 109.43 | 1.204× | 18/18 |
| 低 · 联合 | 9.372 | 106.70 | 1.181× | 18/18 |
| 中 · KL | 9.525 | 104.98 | 1.190× | 17/18 |
| 中 · 联合 | 9.517 | 105.07 | 1.179× | 18/18 |
| 高 · 两者相同 | 9.839 | 101.63 | 1.143× | 17/18 |

中档联合方案比 W8A8 节省 38.96 MiB 权重，和同档纯 KL 速度基本持平，
适合作为下一步扩大验证的候选。优先降低 PPL 可考虑高档。若应用依赖指令遵循
或短题正确率，应保留 W8A8 对照，继续扩大生成评估，不据此切换默认配置。

## 复现

使用已配置 MSVC 的终端、Release 构建目录、本地 MPF 模型及包含 transformers 与
tokenizers 的 Python 环境。输出放在构建目录，避免改动基线文件。

```powershell
cmake --build build-decode-native --target tinyinfer_int4_probe tinyinfer_int4_bench
$py='./build-miniprefix-env/Scripts/python.exe'
$model='build-miniprefix-models/smollm2-135m-instruct'
$probe='build-decode-native/benchmarks/tinyinfer_int4_probe.exe'
$bench='build-decode-native/benchmarks/tinyinfer_int4_bench.exe'
$src='docs/benchmarks/int4-objective'
$out='build-decode-native/objective'
New-Item -ItemType Directory -Force $out
Copy-Item "$src/calibration.txt","$src/extra.json" $out
& $py -B benchmarks/int4_objective.py $model $out $probe
if ($LASTEXITCODE) {throw 'calibration failed'}
& $py -B benchmarks/check_int4_objective_probe.py $model $out $probe
if ($LASTEXITCODE) {throw 'probe test failed'}
& $py -B benchmarks/int4_objective_eval.py $model $out --exe $bench
if ($LASTEXITCODE) {throw 'evaluation failed'}
& $py -B -m unittest discover -s benchmarks -p 'test_int4*.py'
```

省略 `--exe` 可从已有 CSV 重放静态候选、选层与验收汇总。
独立探针测试取上一阶段的 G64 仅恢复输出头方案，抽取英文、中文和 Python
三篇文本的第 1、16、32、64 个目标，对照原始逐步 Decode 损失。
该测试仅验证数值实现，不参与选层或更改校准数据。
