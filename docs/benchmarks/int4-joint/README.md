# P10.6.3 · SmolLM2 联合误差与迭代恢复

基于 [P10.6.2](../int4-selective/README.md) 的 `e249129`。本轮固定 G64 W4A8 与
INT8 输出头，只改变各层投影精度。这样同预算静态方案和迭代方案的差异来自选层，
不混入分组大小或输出头精度变化。实验没有修改默认推理配置。

## 选层与复核

1. 沿用上一阶段八条前缀得到的[逐投影代价和 KL](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-selective/sensitivity.csv)。
   静态对照每档独立求解一次 0/1 背包，中档与上一阶段的 `pinned.plan` 选择相同。
2. 另用 [24 条英文、中文及代码前缀](calibration.txt)，为每个完整配置测量
   KL(P8 ∥ P候选)。每条单独 Prefill，比较末位全词表，按前缀等权平均。
   参考为相同分组的 G64 W8A8。校准进程驻留两份权重，只交换掩码变化的矩阵，
   重新创建推理上下文。恢复全部矩阵时 KL 必须为零。
3. 从仅保留输出头开始，按低、中、高逐档放宽预算。每轮保留当前解，
   尝试在剩余预算内补齐投影，并分别解锁层号模 3 的一个分组。
   固定其余已选矩阵，对可选矩阵分别给 Attention 或 FFN 的静态分数乘 3，
   重新求背包以产生不同候选。首轮还包括同预算完整静态解。
4. 直接选择实测联合 KL 最低的候选，同分优先占用更少的权重字节。
   无改善则停止，每档至多三轮。允许局部撤销已恢复矩阵，不保证全局最优。
   每个候选核对实测打包字节数，选中配置在独立进程重新加载时再次校验。

[全部 29 个唯一掩码](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/trace.csv) 按层依次编码 Q、K、V、O、Up、Gate、Down，
末位为输出头，1 表示 INT8。[逐轮记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/iterations.csv) 可从掩码和分数离线重放。
[预算与配置](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/plans.csv) 包含分组缩放系数，额外的 FP32 输入嵌入与归一化向量
约 108.13 MiB。预算不限制加载峰值、KV 或进程工作集。

| 打包上限（字节） | 静态 → 迭代投影数 | 静态 KL | 迭代 KL | 降幅 | 迭代 Q/K/V/O/Up/Gate/Down |
|---:|---:|---:|---:|---:|---|
| 94,003,200 | 53 → 34 | 0.30772 | 0.27643 | 10.2% | 0/8/20/0/2/0/4 |
| 98,205,696 | 77 → 59 | 0.25209 | 0.20044 | 20.5% | 0/17/28/1/3/2/8 |
| 106,610,688 | 118 → 88 | 0.17056 | 0.14188 | 16.8% | 0/25/30/3/10/8/12 |

六套计划均用满各自预算。低档第一轮恢复 34 个投影，第二轮换出 1 个、换入 6 个，
第三轮换出 6 个、换入 1 个。KL 从仅恢复输出头的 0.43686 依次降至 0.29245、
0.27819、0.27643。中、高档均在第二轮停止。迭代方案选择更多大尺寸 FFN 投影，
所以相同字节下投影总数较少。

## 验收设计

模型为 SmolLM2-135M-Instruct。Windows、i9-13980HX、MSVC Release、AVX-VNNI，
16 线程 Hybrid、自适应等待 40 µs、联合派发，Decode 线程组为 6/1/1/6/9/9/9/16。
验收参考沿用 W8A8 G128，区别于选层时控制分组变量使用的 G64。

- [冻结输入](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/inputs.json) 保留原有三篇文本与五道聊天题，
  [新增](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/extra.json) 故事、科普、邮件、中文叙事、Python 和 SQL 六篇文本及十道聊天题。
  合计 1,139 个真实下一词预测目标，其中新增部分 726 个。按 token 平均 NLL 后取指数。
  校准没有使用验收文本、标签或答案。不同代码样本会共享语法片段，例如
  `if __name__ ==`，回归检查校准前缀与验收文档起始上下文无重复。
- 每篇前 32 个 token 做 Prefill，随后固定原文 Decode 64 步。
  [逐位置误差](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/logits.csv) 包含 Prefill 末位与 64 个 Decode 位置，共 585 个位置，
  每次覆盖 49,152 个 logits。与[完整损失记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/loss.csv) 交叉核对首选 token。
  Top-1 是与参考模型的一致率，不是与真实标签的匹配率。
- 每个候选单独进程预热，加载参考前记录[内存](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/memory.csv)，再与参考逐篇交换顺序
  各测两轮。每轮与预热 logits 逐位比较。[计时](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/decode.csv) 只包含 Decode，
  报告 18 对耗时比的中位数。不同进程可能遇到不同频率，跨方案比较优先看配对加速。
- 独立贪心生成至 EOS 或 32 个 token。12 道有标准短答案，3 道开放题。
  严格匹配忽略首尾空白、大小写及末尾句点和感叹号。另按词边界检查答案是否出现，
  该指标会把复述选项或否定句也算作命中。详见[生成内容](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/answers.json)。

## 结果与取舍

**低预算优先考虑迭代方案，高预算继续保留静态方案作质量基线。** 三档联合 KL
都下降，RMSE 也都下降，但只有低档在新增六篇文本上改善了 PPL。
详见[完整汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/summary.csv)与[新增文本及聊天题统计](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-joint/held_out.csv)。

| 方案 | 权重 MiB | 工作集 MiB | ms/token | token/s | 配对加速 | MAE | RMSE | Top-1 / 585 | PPL | 新增 PPL | 含答案 / 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W8A8 G128 | 240.75 | 258.78 | 10.849 | 92.17 | 1.000× | 0 | 0 | 585 | 18.88 | 9.54 | 8 |
| G64 仅恢复输出头 | 193.77 | 212.04 | 9.824 | 101.80 | 1.167× | 2.093 | 2.666 | 374 | 25.72 | 13.41 | 6 |
| 低 · 静态 | 197.78 | 216.04 | 9.593 | 104.24 | 1.156× | 1.484 | 1.937 | 427 | 23.51 | 12.08 | 5 |
| 低 · 迭代 | 197.78 | 215.48 | 9.501 | 105.26 | 1.172× | 1.447 | 1.879 | 426 | 22.55 | 11.59 | 7 |
| 中 · 静态 | 201.79 | 220.60 | 9.133 | 109.49 | 1.143× | 1.428 | 1.866 | 441 | 22.06 | 10.99 | 8 |
| 中 · 迭代 | 201.79 | 219.66 | 9.424 | 106.11 | 1.160× | 1.325 | 1.748 | 446 | 21.90 | 11.05 | 6 |
| 高 · 静态 | 209.81 | 228.08 | 9.310 | 107.41 | 1.106× | 1.290 | 1.676 | 453 | 20.80 | 10.41 | 8 |
| 高 · 迭代 | 209.81 | 227.53 | 9.589 | 104.29 | 1.118× | 1.167 | 1.516 | 454 | 21.03 | 10.56 | 6 |

- **低档**相对 W8A8 少用 42.97 MiB 权重，18 对计时中赢了 17 对。
  对比同预算静态方案，9 篇中 8 篇的 PPL 下降，合并 PPL 降低 4.1%。
  但首选 token 一致数少 1 个，最大绝对误差由 17.48 增至 18.00。
- **中档**合并 PPL 降低 0.7%，新增文本 PPL 却略升。RMSE 降低 6.3%，
  最大绝对误差由 19.62 增至 21.75。不能认为每个位置都得到改善。
- **高档**迭代方案在混合精度候选中 RMSE 最低，最大绝对误差也降至 11.37。
  但其合并 PPL 比静态高 1.1%，新增文本上也有回退。
  校准只评价各前缀末位与参考分布的距离，不能保证真实目标 token 的似然提高。
- **生成**所有方案严格匹配均为 0/12，完整句子会被判错。
  高档静态答出 Bonjour 和 3 + 5 = 8，迭代方案重复英文并将加法答成 11。
  三个迭代方案都能给出狗会叫的正确答案，但只有低档的回答中出现 Mars，
  且同一句还声称它是第二大行星。含答案次数只能描述输出，不能充当准确率。
- **计时**W8A8 的汇总值取所有候选配对基线的中位数，候选的配对 W8A8 中位数
  从 10.37 到 11.26 ms/token。各候选与 W8A8 有直接配对，静态和迭代之间没有直接
  配对，不能据此判定两种选层算法存在稳定速度差。PPL 受测试集组成影响，
  不应与上一阶段三篇文本的汇总值直接比较。

## 复现

从已配置 MSVC 的终端运行，使用本地模型与已安装 transformers 和 tokenizers 的
Python 环境。选择阶段只读取模型、前缀与 P10.6.2 的静态先验。
验收阶段再读取独立语料。下列命令将输出写入构建目录，保留原始记录。

```powershell
cmake --build build-decode-native --target tinyinfer_int4_probe tinyinfer_int4_bench
$py='./build-miniprefix-env/Scripts/python.exe'
$model='build-miniprefix-models/smollm2-135m-instruct'
$probe='build-decode-native/benchmarks/tinyinfer_int4_probe.exe'
$bench='build-decode-native/benchmarks/tinyinfer_int4_bench.exe'
$src='docs/benchmarks/int4-joint'
$out='build-decode-native/joint'
New-Item -ItemType Directory -Force $out
Copy-Item "$src/calibration.txt","$src/extra.json" $out
& $py -B benchmarks/int4_joint.py $model $out $probe
if ($LASTEXITCODE) {throw 'selection failed'}
& $py -B benchmarks/check_int4_joint_probe.py $model $out $probe
if ($LASTEXITCODE) {throw 'probe test failed'}
& $py -B benchmarks/int4_joint_eval.py $model $out --exe $bench
if ($LASTEXITCODE) {throw 'evaluation failed'}
& $py -B -m unittest discover -s benchmarks -p 'test_int4*.py'
```

省略 `--exe` 可从保存的 CSV 重放搜索并重算验收指标。重放会检查每个提议的
掩码、开销和 KL，核对最终计划、运行时权重字节、逐位置预测目标及计时配对。
