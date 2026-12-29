# P10.3 · W8A32 的 AVX2 内核

沿用 [P10.2 的 MPFQ0001](../offline-int8/README.md) 和 G128 INT8 输出头。权重、Scale、FP32 激活与 KV 布局均不变。没有引入激活量化、整数点积或额外的反量化工作区。

## 内核选择

- 单行完整面板继续走 64 列 GEMV。按组递增索引读取 Scale，避免热循环中的整数除法。
- 多行按 16 列处理。普通乘加保留 4 行分块，余下 2、3 行共享一次权重读取和转换。融合乘加路径采用 6 行分块，12 个累加器配合两个权重向量和一个激活广播。各组按 K 原顺序累加，组末单独乘 Scale。
- 紧凑尾面板和跨步输入也可按 8 列向量化，剩余不足 8 列用标量。非 AVX2 构建保留原标量路径。
- 编译器原本定义 __FMA__ 时继续使用 FMA。MSVC 的原生 AVX2 构建默认仍使用分离乘加，可在支持 FMA 的机器上用 `-DTINYINFER_MSVC_INT8_FMA=ON` 单独启用 INT8 权重的融合乘加。此选项依赖 `TINYINFER_ENABLE_NATIVE_ARCH=ON`，无运行时 CPU 探测。FP32 内核继续遵循原编译器策略。
- 试过在普通乘加上直接采用 6 行分块、对完整面板特化常量步长，以及按 INT8 存储大小下调 Hybrid 线程数。没有观察到稳定收益，均未采用。

## SmolLM2-135M-Instruct

Windows、MSVC Release、AVX2，单请求，不绑核。base 为开发前保留的 P10.2 静态库，simd 为默认 P10.3，fma 为打开上述选项的 P10.3。三个库使用相同的 benchmark 代码。每版 6 个独立进程，后 9 次执行反转前 9 次顺序。每个进程测试单线程及 Hybrid 16 线程，提示长 8、32、33。每个组合预热 1 轮，记录 5 轮，每轮测 prefill 和 8 步强制输入 decode。单列 prefill 取 30 次中位数，decode 取三个长度共 90 个轮内步均值的中位数。排除加载和创建上下文。原始记录见 [results.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a32-simd/results.csv)。

| 线程 | 版本 | Prefill 8 ms | Prefill 32 ms | Prefill 33 ms | Decode ms/步 |
|---:|---|---:|---:|---:|---:|
| 1 | base | 53.659 | 182.553 | 213.104 | 16.449 |
| 1 | simd | 51.284 | 183.857 | 218.587 | 16.739 |
| 1 | fma | 47.210 | 154.621 | 166.343 | 14.469 |
| 16 | base | 44.148 | 108.331 | 126.199 | 16.699 |
| 16 | simd | 46.078 | 109.555 | 126.956 | 17.919 |
| 16 | fma | 40.310 | 102.672 | 118.460 | 16.027 |

相对 base，fma 单线程 Prefill 32 和 Decode 耗时分别下降 15.3% 和 12.0%，Hybrid 下分别下降 5.2% 和 4.0%。simd 的 Decode 中位数分别增加 1.8% 和 7.3%。默认路径仅在部分形状获益，未观察到端到端普遍加速。对需要保持原舍入的应用保留默认设置，接受数值微差时可单独测试 FMA。

每进程导出两种线程配置 × 三种长度 × 9 个位置，合计 54 组 49152 维 FP32 logits。每次计时均检查本进程输出与预热结果逐字节一致。跨进程重复结果相同，simd 和 base 逐字节一致。fma 对 base 的最大绝对误差为 7.439e-5，平均绝对误差为 6.706e-6，54/54 个首选 token 相同。两种线程配置复用了同一批输入，不能将 54 组输出视为独立的质量样本。FMA 改变浮点舍入，不能保证任意输入上的生成完全一致。

## 局部投影

单线程重复使用同一份 G128 权重，K=576。每版 3 个进程，每个形状预热一次并计时 11 轮，报告 33 个轮内单次耗时的中位数。N=63 专门覆盖紧凑尾列，N=1536 对应 Up/Gate 宽度。热权重结果不代表实际模型的跨层读取。原始记录见 [tiles.csv](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a32-simd/tiles.csv)。

| N | M | base µs | simd µs | fma µs |
|---:|---:|---:|---:|---:|
| 63 | 1 | 16.53 | 4.71 | 5.34 |
| 63 | 3 | 16.03 | 11.65 | 9.41 |
| 63 | 8 | 38.70 | 29.95 | 24.35 |
| 63 | 32 | 159.09 | 119.92 | 93.84 |
| 1536 | 1 | 57.09 | 58.63 | 31.98 |
| 1536 | 3 | 165.35 | 116.87 | 69.73 |
| 1536 | 8 | 256.30 | 279.15 | 180.45 |
| 1536 | 32 | 1046.10 | 1146.20 | 632.00 |

默认路径对紧凑单行尾面板约快 3.51 倍，三行宽投影约快 1.41 倍。完整面板 8、32 行的计时分别增加约 9% 和 10%。这些形状原先已经能整除 4 行分块，没有尾行可消除。不同进程的频率和核心调度均未固定，不能直接把波动归因于某一条指令。

## 复测

将两个 benchmark 源文件也用于 P10.2 基线构建，或把同样的 benchmark 对象文件与留存的 P10.2 静态库链接。以下以 FMA 版本为例。每次输出 logits 使用新路径，文件按线程、提示长度、步骤顺序连续存储，无文件头。

```powershell
cmake -S . -B build-p103-native-fma -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_MSVC_INT8_FMA=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-p103-native-fma --target tinyinfer_packing_bench tinyinfer_projection_bench
$q='build-miniprefix-models/smollm2-135m-instruct/model-g128.mpfq'
./build-p103-native-fma/benchmarks/tinyinfer_packing_bench.exe $q --offline build-p103-native-fma/sample.bin
./build-p103-native-fma/benchmarks/tinyinfer_projection_bench.exe --int8-tiles
$d='docs/benchmarks/w8a32-simd'
python "$d/compare.py" "$d/results.csv" --tiles "$d/tiles.csv"
```

汇总时在每份 CSV 前加 run、variant 两列，分别为进程序号和版本名。若保存了所有原始 logits，将其命名为 `ab103-<run>.bin`，向 compare.py 追加 `--dumps 目录` 即可检查一致性。原始 logits 不纳入版本控制。
