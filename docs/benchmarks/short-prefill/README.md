# P9.4 短提示的 FP32 投影分派

以 [P9.3](../prefill-gemm/README.md) 提交 0db058e 为基线。Windows、i9-13980HX、MSVC Release、AVX2。同一二进制通过 `enable_short_prefill(false)` 恢复 P9.3 分块。绝对耗时受系统负载影响，使用同轮配对比较。

P9.3 的 4×16 微内核在 2–4 行时只需一个行块。此时将 K 块从 64 缩到 16，每次扫完所有列，再继续下一个 K 块。这样可连续访问相邻列，代价是更频繁地读写输出部分和。权重布局、K 累加顺序和 Workspace 保持不变。

初筛 pilot.csv 在三种宽度均使用候选策略。192 列 K/V 在 2、3、4 行的配对加速中位数为 0.94×、1.01×、1.16×。最终对 512–1536 列启用，最多保留 24 KiB 输出部分和。该范围是启发式选择，实模测到其中的 576 和 1536 列。仍需满足 AVX2、内维连续、列数为 16 倍数和非零 K。单行 decode 和超过 4 行的块沿用原路径。

## SmolLM2-135M-Instruct

每进程、每长度先预热一次，交替先后顺序测四轮。每轮测一次 prefill 后强制输入 8 个 token，逐字节对照 prefill 末行和每步 decode 的完整词表。两进程共 288 对输出，14,155,776 个 logits 全部相同。36 token 只有末尾 4 行启用新分块。

| token 数 | prefill 旧→新 ms | FFN 投影 ms | Q/K/V/O 投影 ms | 配对加速 | 提速轮次 | decode 旧→新 ms/步 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 195.68→153.72 | 123.01→85.73 | 37.78→31.01 | 1.32× | 8/8 | 129.06→124.69 |
| 3 | 243.41→163.80 | 157.14→86.94 | 46.53→36.24 | 1.49× | 8/8 | 129.95→126.26 |
| 4 | 281.59→205.71 | 182.14→112.76 | 55.34→46.83 | 1.41× | 8/8 | 127.89→126.18 |
| 36 | 1360.17→1291.55 | 849.40→771.10 | 285.66→277.68 | 1.06× | 8/8 | 131.53→130.34 |

耗时取八轮中位数，decode 每轮先对八步取平均。加速取各轮旧耗时除以新耗时的中位数。计时覆盖前向调用，排除加载和结果比较。

## 轮换权重微基准

沿用至少 64 MiB 的轮换权重，每个进程预热一次，轮换三种策略的全部六种执行顺序各两次。每次遍历后比较三个输出的全部元素。下表是两进程共 24 轮单次投影中位数和配对加速中位数。K/V 分派相同，作为噪声参照。

| 投影 | 行数 | P9.3 µs | 通用 256 列 µs | P9.4 µs | P9.3 / P9.4 | 256 列 / P9.4 |
|---|---:|---:|---:|---:|---:|---:|
| q_o | 2 | 431.89 | 405.54 | 310.52 | 1.31 | 1.34 |
| q_o | 3 | 584.42 | 538.21 | 408.65 | 1.34 | 1.28 |
| q_o | 4 | 611.01 | 631.23 | 476.34 | 1.31 | 1.34 |
| k_v | 2 | 129.16 | 140.49 | 125.91 | 1.01 | 1.06 |
| k_v | 3 | 191.64 | 174.02 | 183.25 | 1.06 | 0.98 |
| k_v | 4 | 246.22 | 213.86 | 242.57 | 0.99 | 0.88 |
| up_gate | 2 | 1282.18 | 1050.78 | 799.81 | 1.63 | 1.30 |
| up_gate | 3 | 1779.34 | 1405.29 | 888.01 | 1.93 | 1.52 |
| up_gate | 4 | 2090.86 | 1696.37 | 1084.44 | 1.91 | 1.55 |
| down | 2 | 1208.96 | 1094.43 | 868.71 | 1.35 | 1.26 |
| down | 3 | 1552.76 | 1430.76 | 1130.75 | 1.40 | 1.27 |
| down | 4 | 1696.35 | 1763.78 | 1344.45 | 1.32 | 1.30 |

## 复现

沿用 P9.3 原生构建目录。pilot.csv 保存初筛，micro 和 model 文件为最终分派。

```powershell
cmake --build build-decode-native --target tinyinfer_projection_bench tinyinfer_mpfx_profile
$folder='build-decode-native/p94'
New-Item -ItemType Directory -Force $folder | Out-Null
foreach ($trial in 1..2) {
    ./build-decode-native/benchmarks/tinyinfer_projection_bench.exe --compare-short | Set-Content -Encoding ascii "$folder/micro$trial.csv"
    if ($LASTEXITCODE) {exit 1}
    ./build-decode-native/benchmarks/tinyinfer_mpfx_profile.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf --compare-short | Set-Content -Encoding ascii "$folder/model$trial.csv"
    if ($LASTEXITCODE) {exit 1}
    Write-Output "pair $trial complete"
}
```
