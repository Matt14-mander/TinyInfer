# P9.3 多行 Prefill GEMM

基于 [P9.2](../gemv-cpu/README.md) 的 0b40d67。Windows、i9-13980HX、MSVC Release、native arch，FP32 SIMD 宽度 8。保持 K×N 权重布局、K 累加次序与原有 FMA 编译条件。无需额外打包或工作区。

AVX2 按 64 列 × 64 个 K 元素分块，每块最多 16 KiB 权重。4×16 微内核复用两个权重向量，维护 8 个独立累加器。首个 K 块从零开始，后续块读回部分和。尾部按 1、2、3 行分别实例化。仅多行 Q/K/V、输出和 FFN 投影启用此路径，要求 K 非零、输入内维连续、输出宽度为 16 的正倍数。其他形状或无 AVX2 时使用原 GEMM。单行投影、末行 LM Head 和 KV 写入方式保持 P9.2 行为。

## SmolLM2-135M-Instruct FP32

同一进程、同一计划、两个独立上下文，旧路径用 `enable_prefill_gemm(false)`，两边均启用 GEMV 和分段计时，交替执行先后顺序。容量 72，每块最多 32 个 token。每个长度每进程预热一轮、记录四轮，每轮 prefill 后强制输入 8 个固定 token。模型加载、结果比较在计时外。三个进程共记录 324 对完整词表输出，含 prefill 末行和逐步 decode，共 15,925,248 个 logits 逐字节相同。未比较 prefill 中间行的词表输出。

| token 数 | prefill 旧→新 ms | FFN 投影 ms | Q/K/V/O 投影 ms | 配对加速 | 提速轮次 | decode 旧→新 ms/步 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48.95→50.73 | 26.68→26.89 | 12.31→12.31 | 0.96× | 4/12 | 51.34→50.96 |
| 15 | 180.15→116.26 | 107.43→65.91 | 37.45→21.17 | 1.47× | 12/12 | 54.65→55.26 |
| 64 | 572.85→381.12 | 349.34→199.82 | 107.91→66.08 | 1.45× | 12/12 | 47.06→48.66 |

step=0 计 prefill，step=1…8 每轮取平均。耗时分别取 12 轮中位数，加速取每轮旧耗时/新耗时的中位数。单行和 decode 路径相同，可用来观察计时波动。64 token 包含两个完整块。多行收益集中在 FFN 和注意力投影。数据只覆盖单请求 CPU 前向调用。

## 轮换权重的单次投影耗时

沿用 [P9.1](../projection-cpu/README.md) 形状和至少 64 MiB 轮换工作集。单位 µs，每进程取七次中位数，再取三个进程中位数。CSV 中 column_tile 为 0 时，单行选择 GEMV，多行选择新内核。32 列是默认旧内核，256 列是调参对照。

| 投影 | 行数 | 32 列 | 256 列 | 新内核 | 32 列 / 新内核 |
|---|---:|---:|---:|---:|---:|
| Q/O | 4 | 166.48 | 120.14 | 152.24 | 1.09× |
| K/V | 4 | 63.62 | 48.29 | 35.52 | 1.79× |
| Up/Gate | 4 | 560.50 | 366.77 | 423.44 | 1.32× |
| Down | 4 | 526.70 | 454.27 | 401.30 | 1.31× |
| Q/O | 15 | 343.89 | 313.91 | 230.57 | 1.49× |
| K/V | 15 | 126.45 | 116.21 | 72.81 | 1.74× |
| Up/Gate | 15 | 1015.49 | 1074.74 | 655.61 | 1.55× |
| Down | 15 | 1090.34 | 973.85 | 690.83 | 1.58× |
| Q/O | 32 | 751.42 | 650.06 | 371.01 | 2.03× |
| K/V | 32 | 229.44 | 202.03 | 112.42 | 2.04× |
| Up/Gate | 32 | 2108.57 | 1960.11 | 1021.59 | 2.06× |
| Down | 32 | 1967.07 | 1705.87 | 1195.23 | 1.65× |

固定顺序的微基准存在波动，首轮 4 行和 15 行 Up/Gate 均慢于默认旧内核。4 行 Q/O 和 Up/Gate 的三次中位数仍慢于 256 列对照。后续可针对短 prompt 增加交替顺序测量，验证是否值得按形状调整分派。

## 复现

沿用 P9.2 构建目录。原始数据在本目录的 micro1–3.csv 和 model1–3.csv。

```powershell
cmake --build build-decode-native --target tinyinfer_projection_bench tinyinfer_mpfx_profile
$folder='build-decode-native/p93'
New-Item -ItemType Directory -Force $folder | Out-Null
foreach ($trial in 1..3) {
    ./build-decode-native/benchmarks/tinyinfer_projection_bench.exe | Set-Content -Encoding ascii "$folder/micro$trial.csv"
    if ($LASTEXITCODE) {exit 1}
    ./build-decode-native/benchmarks/tinyinfer_mpfx_profile.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf --compare-prefill | Set-Content -Encoding ascii "$folder/model$trial.csv"
    if ($LASTEXITCODE) {exit 1}
    Write-Output "pair $trial complete"
}
```
