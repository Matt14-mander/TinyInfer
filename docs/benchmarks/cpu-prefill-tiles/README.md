# P11.7.4.2.1 · AVX-VNNI 批量 FFN 微内核

## 变更范围

沿用 [P11.7.4.1](../cpu-prefill-gemm/README.md) 的 G64 W8A8 预交错权重、分组舍入、
列块派发与计算口径。仅优化批量 Prefill（包括混合批次）的 Up、Gate 和 Down。
QKV、O、Head、单请求与纯 Decode 沿用原路径。无新权重格式、持久化偏置或工作区。

原 gemm4x32 每次处理 32 列，分两次各算 16 列。新内核也按 16 列做寄存器分块。
每个 K 组有独立输入和权重比例。为了用无符号激活乘有符号权重的 VPDPBUSD，
先将激活字节的符号位翻转，等价于加 128。每组的有符号点积为

```
sum((x + 128) * w) - 128 * sum(w)
```

基线在每四行中重算校正。R4、R5、R6 每个 16 列片只计算一次负校正，用它初始化
4、5、6 行累加器，再执行整数点积。额外的权重扫描由该组所有完整行块分摊。
余行由原有双行和单行路径处理，尾列和不满足 K4 条件的组保持回退。
各 K 组仍按原顺序应用 FP32 scale 和累加，G≤128 时中间整数值在 int32 范围内。

## 寄存器压力

从 MSVC x64 Release 的 matmul_kernel.cpp.obj 逐个提取 COMDAT，使用 GNU objdump
反汇编。统计每个内层 K 循环的静态指令和出现过的不同 YMM 编号。排除函数入口保存、
新内核的一次性校正循环、结果写回与余行。详见[寄存器数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/pressure.csv)。

| 方案 | 行累加器 | 每次 K4 的 VPDPBUSD | YMM 编号数 | 256 位栈读 / 写 |
|---|---:|---:|---:|---:|
| 原 4×32 | 8 | 10 | 15 | 0 / 2 |
| R4 | 8 | 8 | 13 | 0 / 0 |
| R5 | 10 | 10 | 15 | 0 / 0 |
| R6 | 12 | 12 | 16 | 1 / 1 |

基线另有两条偏置点积，两个偏置向量在循环内写栈。R6 有一个累加器在同一栈槽反复
读写，R4、R5 未观察到此类向量栈访问。编号数不等于同时存活的寄存器数，结果依赖编译器，
不能用于推算其他构建的实际访存量。R6 对 Gate/Up 的收益不稳定，作为实验选项保留。

## 独立投影

Windows，i9-13980HX，掩码 0x5555，MSVC Release，AVX-VNNI。SmolLM2-135M-Instruct
第 0 层真实权重，确定性激活在计时前量化。1、2、4、8 线程，8 到 1,024 行，
轮换顺序，预跑后计时，每组 12 轮。每次与单线程原 4×32 完整输出逐位对照。
每格依次为 **基线 / R4 / R5 / R6**。计算吞吐为 2MKN 除以耗时，有效带宽以逻辑输入、
权重、FP32 比例和输出字节数计算，共享输入只计一次，未测物理 DRAM 带宽。
[原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/micro.csv)和[完整汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/micro.summary.csv)包含全部线程数及按轮配对加速比。

| 投影 | M | 线程 | μs | GOP/s | GB/s |
|---|---:|---:|---|---|---|
| gate_up | 16 | 4 | 125.20 / 129.60 / 144.50 / 141.15 | 452.26 / 436.91 / 391.86 / 401.16 | 16.67 / 16.10 / 14.44 / 14.78 |
| gate_up | 16 | 8 | 170.30 / 178.00 / 142.20 / 160.50 | 332.49 / 318.11 / 398.19 / 352.79 | 12.25 / 11.72 / 14.67 / 13.00 |
| gate_up | 64 | 4 | 363.35 / 341.00 / 366.80 / 330.85 | 623.35 / 664.20 / 617.48 / 684.58 | 7.45 / 7.93 / 7.38 / 8.18 |
| gate_up | 64 | 8 | 340.50 / 342.90 / 344.90 / 424.20 | 665.18 / 660.52 / 656.69 / 533.93 | 7.95 / 7.89 / 7.84 / 6.38 |
| gate_up | 128 | 4 | 716.25 / 605.65 / 610.30 / 769.15 | 632.44 / 747.93 / 742.23 / 588.94 | 4.93 / 5.83 / 5.79 / 4.59 |
| gate_up | 128 | 8 | 635.60 / 553.85 / 656.15 / 737.60 | 712.69 / 817.88 / 690.37 / 614.13 | 5.56 / 6.38 / 5.38 / 4.79 |
| gate_up | 256 | 4 | 1273.70 / 1403.20 / 1353.30 / 1487.85 | 711.29 / 645.65 / 669.45 / 608.91 | 4.07 / 3.69 / 3.83 / 3.48 |
| gate_up | 256 | 8 | 1324.90 / 1130.05 / 1094.30 / 1334.05 | 683.80 / 801.71 / 827.90 / 679.11 | 3.91 / 4.59 / 4.74 / 3.88 |
| gate_up | 512 | 4 | 2408.95 / 2419.00 / 2361.75 / 2957.15 | 752.17 / 749.04 / 767.20 / 612.73 | 3.52 / 3.51 / 3.59 / 2.87 |
| gate_up | 512 | 8 | 1878.15 / 1937.80 / 2273.05 / 2401.25 | 964.75 / 935.05 / 797.14 / 754.58 | 4.52 / 4.38 / 3.73 / 3.53 |
| gate_up | 1024 | 4 | 6359.70 / 6008.40 / 6272.55 / 8467.45 | 569.82 / 603.14 / 577.74 / 427.98 | 2.37 / 2.51 / 2.41 / 1.78 |
| gate_up | 1024 | 8 | 5557.30 / 4596.70 / 5312.30 / 6880.15 | 652.09 / 788.37 / 682.17 / 526.72 | 2.72 / 3.28 / 2.84 / 2.19 |
| down | 16 | 4 | 52.60 / 51.35 / 51.90 / 55.85 | 538.24 / 551.34 / 545.50 / 506.92 | 19.07 / 19.53 / 19.33 / 17.96 |
| down | 16 | 8 | 56.35 / 45.35 / 48.30 / 54.90 | 502.42 / 624.29 / 586.16 / 515.69 | 17.80 / 22.12 / 20.77 / 18.27 |
| down | 64 | 4 | 218.00 / 197.10 / 206.75 / 205.55 | 519.48 / 574.56 / 547.74 / 550.94 | 5.47 / 6.05 / 5.77 / 5.80 |
| down | 64 | 8 | 184.65 / 160.65 / 163.85 / 165.55 | 613.30 / 704.93 / 691.16 / 684.06 | 6.46 / 7.42 / 7.27 / 7.20 |
| down | 128 | 4 | 561.20 / 409.25 / 393.40 / 408.35 | 403.59 / 553.43 / 575.73 / 554.65 | 2.57 / 3.53 / 3.67 / 3.54 |
| down | 128 | 8 | 451.65 / 366.65 / 351.15 / 372.55 | 501.48 / 617.73 / 645.00 / 607.95 | 3.20 / 3.94 / 4.11 / 3.88 |
| down | 256 | 4 | 913.45 / 805.50 / 797.35 / 738.90 | 495.91 / 562.36 / 568.11 / 613.05 | 2.13 / 2.42 / 2.44 / 2.64 |
| down | 256 | 8 | 844.05 / 666.20 / 631.25 / 657.10 | 536.68 / 679.95 / 717.60 / 689.37 | 2.31 / 2.92 / 3.09 / 2.96 |
| down | 512 | 4 | 1598.95 / 1605.70 / 1505.00 / 1510.90 | 566.60 / 564.22 / 601.97 / 599.62 | 1.85 / 1.84 / 1.96 / 1.96 |
| down | 512 | 8 | 1757.55 / 1356.45 / 1348.55 / 1557.15 | 515.47 / 667.90 / 671.81 / 581.81 | 1.68 / 2.18 / 2.19 / 1.90 |
| down | 1024 | 4 | 3444.65 / 3003.15 / 2997.75 / 2869.05 | 526.02 / 603.35 / 604.43 / 631.55 | 1.44 / 1.66 / 1.66 / 1.73 |
| down | 1024 | 8 | 3259.30 / 2491.35 / 2576.50 / 2835.30 | 555.93 / 727.29 / 703.26 / 639.06 | 1.53 / 2.00 / 1.93 / 1.75 |

## 分块对照和选择

完整模型使用 Paged KV，页长 16，30 层，[真实文本](../int4-objective/samples.txt)。
在同一进程内轮换五种分块顺序，每组五轮。下表 Auto 指初选组合（W8A8Tile::Mixed），
64 行起 Gate/Up 使用 R4，Down 使用 R5。两次独立进程分别保留
[主测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/paged.csv)、[主测汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/paged.summary.csv)、[复测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/repeat.csv)、[复测汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/repeat.summary.csv)。
FFN 耗时仅含三个矩阵投影，不含激活、归一化与量化。整批计时包含同步 Runner 的
append_batch 和算子插桩，排除上下文创建、采样、排队和 Decode。中位数分别计算。

| B × L | 线程 | 主测 ms（基线 / R4 / R5 / R6 / Auto） | 复测 ms（基线 / Auto） | 主测 FFN ms（基线 / Auto） | 主测吞吐 Token/s（基线 / Auto） |
|---|---:|---|---|---|---|
| 4 × 4 | 4 | 27.44 / 32.59 / 26.39 / 28.25 / 27.26 | 23.34 / 24.50 | 10.03 / 9.78 | 583.18 / 586.98 |
| 4 × 4 | 8 | 67.02 / 25.44 / 28.05 / 32.86 / 76.42 | 23.82 / 22.99 | 26.28 / 28.78 | 238.73 / 209.38 |
| 8 × 8 | 4 | 57.99 / 50.11 / 50.63 / 58.03 / 49.10 | 47.34 / 46.01 | 25.52 / 20.40 | 1103.59 / 1303.56 |
| 8 × 8 | 8 | 53.21 / 53.74 / 50.96 / 50.87 / 51.27 | 51.34 / 50.08 | 22.75 / 20.44 | 1202.79 / 1248.32 |
| 8 × 16 | 4 | 93.42 / 85.60 / 93.12 / 88.96 / 82.50 | 99.24 / 84.95 | 42.09 / 33.64 | 1370.21 / 1551.54 |
| 8 × 16 | 8 | 97.39 / 83.22 / 81.21 / 99.29 / 84.63 | 87.48 / 85.93 | 42.85 / 32.08 | 1314.24 / 1512.41 |
| 16 × 16 | 4 | 160.27 / 171.00 / 157.37 / 162.90 / 167.19 | 154.94 / 158.06 | 70.92 / 68.46 | 1597.33 / 1531.17 |
| 16 × 16 | 8 | 143.03 / 158.05 / 143.89 / 171.50 / 154.07 | 135.96 / 146.70 | 59.81 / 61.64 | 1789.87 / 1661.57 |
| 8 × 64 | 4 | 385.34 / 381.65 / 359.55 / 429.64 / 381.44 | 317.74 / 312.22 | 155.64 / 153.92 | 1328.70 / 1342.29 |
| 8 × 64 | 8 | 330.99 / 291.73 / 320.96 / 356.59 / 311.36 | 262.31 / 260.52 | 127.65 / 116.88 | 1546.89 / 1644.42 |
| 8 × 128 | 4 | 820.79 / 830.73 / 801.86 / 905.96 / 760.32 | 743.86 / 733.10 | 334.72 / 286.77 | 1247.57 / 1346.80 |
| 8 × 128 | 8 | 722.56 / 698.59 / 675.78 / 843.72 / 642.47 | 635.15 / 570.24 | 294.60 / 238.93 | 1417.19 / 1593.84 |

256 行的两个线程档在主测和复测均回退。8 线程主测从 143.03 增至 154.07 ms，
复测从 135.96 增至 146.70 ms。单线程独立扫描也未见稳定收益。最终 Auto 在单线程、
不足 64 行、非 G64 或不支持预交错 AVX-VNNI 时保留基线，并针对 SmolLM2 的
576×1536 和 1536×576 两种矩阵保留 256 行基线。这是本机经验规则，不外推到其他矩阵。
原始 CSV 和汇总的 auto 在 tiles 模式代表初选组合，在 verify 模式代表最终策略。

## 最终策略复核

重新启动进程，每组 8 轮，交替执行原 4×32 与最终 Auto，分别记录[原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/verify.csv)和
[汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-tiles/verify.summary.csv)。每格为 **基线 / 最终策略**。16、256 行为相同内核的噪声对照。
加速比按两组中位数求比，胜出轮数按配对的整批耗时统计。

| B × L | 线程 | Gate/Up ms | Down ms | 整批 ms | 新增 Token/s | 吞吐变化 | 更快轮次 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 4 | 4.32 / 4.53 | 2.28 / 2.27 | 18.33 / 18.13 | 873.01 / 882.46 | +1.1% | 3/8 |
| 4 × 4 | 8 | 4.22 / 4.02 | 2.12 / 2.15 | 18.48 / 18.51 | 865.84 / 864.49 | -0.2% | 5/8 |
| 8 × 8 | 4 | 12.12 / 10.76 | 7.16 / 6.21 | 44.19 / 41.14 | 1448.33 / 1555.81 | +7.4% | 6/8 |
| 8 × 8 | 8 | 9.76 / 8.72 | 5.76 / 4.91 | 38.38 / 35.63 | 1667.45 / 1796.38 | +7.7% | 8/8 |
| 8 × 16 | 4 | 19.83 / 18.79 | 15.33 / 12.63 | 79.74 / 77.88 | 1605.30 / 1643.45 | +2.4% | 6/8 |
| 8 × 16 | 8 | 17.00 / 16.59 | 12.53 / 10.58 | 71.55 / 68.73 | 1788.88 / 1862.35 | +4.1% | 4/8 |
| 16 × 16 | 4 | 35.84 / 35.87 | 24.80 / 26.11 | 141.00 / 143.40 | 1815.66 / 1785.28 | -1.7% | 4/8 |
| 16 × 16 | 8 | 29.32 / 28.90 | 21.46 / 21.83 | 123.61 / 122.34 | 2071.11 / 2092.54 | +1.0% | 5/8 |
| 8 × 64 | 4 | 68.39 / 68.96 | 45.87 / 42.68 | 291.14 / 289.46 | 1758.61 / 1768.84 | +0.6% | 4/8 |
| 8 × 64 | 8 | 55.33 / 55.41 | 44.75 / 35.38 | 261.18 / 248.34 | 1960.32 / 2061.73 | +5.2% | 7/8 |
| 8 × 128 | 4 | 179.10 / 172.67 | 102.16 / 88.37 | 702.89 / 692.86 | 1456.84 / 1477.93 | +1.4% | 5/8 |
| 8 × 128 | 8 | 143.48 / 128.76 | 94.91 / 74.40 | 581.05 / 547.50 | 1762.34 / 1870.31 | +6.1% | 7/8 |

正式启用的 64、128、512、1,024 行在这轮 4 和 8 线程下均提高吞吐。8 线程、1,024 行的
Gate/Up 中位数下降 10.3%，Down 下降 21.6%，整批由 581.05 降至 547.50 ms。
4 线程、512 行的吞吐仅提高 0.6%，配对 4 胜 4 负，不能据此认定有稳定收益。
16、256 行走相同内核仍有波动。两次五路扫描与最后验证之间运行状态有差异，只比较同轮结果。

## 正确性与复现

3,072 次独立投影组输出均与单线程基线逐位一致。两轮五路对照和最终验证共检查
13,728 行 FP32 logits，每行 49,152 维。每请求对比 Prefill 末行与贪心采样后一步
Decode，两者均与独立 Dense 逐请求路径逐位一致。Windows CTest 64/64，
WSL Ubuntu 22.04 核心测试 9/9，Python 53/53。Windows 和 Linux 各自另通过
240 行 Dense、7 和 16 Token 分页混合批次数值对照。性能与寄存器数据仅来自 Windows。

在仓库根目录用开启 TINYINFER_BUILD_BENCHMARKS 的 Release 构建。分块实验要求
AVX-VNNI，不支持时会拒绝生成误导性的对比。按本机拓扑调整掩码。

```powershell
cmake --build build-decode-native --target miniprefix_prefill_gemm
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_gemm.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','micro','12','tiles'],stdout=open('build-decode-native/tiles_micro.csv','w')); pin(p,0x5555);exit(p.wait())"
if ($LASTEXITCODE) { exit 1 }
python -m miniprefix.benchmarks.ffn_tiles build-decode-native/tiles_micro.csv 12
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_gemm.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','5','tiles'],stdout=open('build-decode-native/tiles_paged.csv','w')); pin(p,0x5555);exit(p.wait())"
if ($LASTEXITCODE) { exit 1 }
python -m miniprefix.benchmarks.ffn_tiles build-decode-native/tiles_paged.csv 5 --paged
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_gemm.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','5','tiles'],stdout=open('build-decode-native/tiles_repeat.csv','w')); pin(p,0x5555);exit(p.wait())"
if ($LASTEXITCODE) { exit 1 }
python -m miniprefix.benchmarks.ffn_tiles build-decode-native/tiles_repeat.csv 5 --paged
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_gemm.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','8','verify'],stdout=open('build-decode-native/tiles_verify.csv','w')); pin(p,0x5555);exit(p.wait())"
if ($LASTEXITCODE) { exit 1 }
python -m miniprefix.benchmarks.ffn_tiles build-decode-native/tiles_verify.csv 8 --paged --verify
python -m miniprefix.benchmarks.vnni_pressure build-decode-native/CMakeFiles/tinyinfer.dir/src/backend/cpu/matmul_kernel.cpp.obj
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
```
