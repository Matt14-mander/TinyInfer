# P9.2 单行 FP32 GEMV

以 [P9.1](../projection-cpu/README.md) 提交 2415536 为基线。i9-13980HX，Windows、MSVC Release、native arch，8 个 FP32 SIMD lane。沿用 K×N packed 权重，AVX2 路径每次广播一个输入，连续读一行权重，以 4096 列为上限分块更新部分和。保持原内核 K 累加顺序和 FMA 编译条件。少于 8 列、零 K 和未启用 AVX2 的构建走原内核。默认应用于单行 FFN（包括单行尾块）和末行 LM Head。上下文可调用 `enable_gemv(false)` 做对照。

## 矩阵基准

按 P9.1 方法，三进程中位数，单位 µs。FFN 轮换 19 份权重，LM Head 使用单份 108 MiB 权重。CSV 的 column_tile=0 表示专用内核。各配置按固定顺序测量，存在频率和缓存状态波动。

| 投影 | P9.1 历史 32 列 | 同轮 32 列 | 同轮 256 列 | GEMV | 同轮 32 列 / GEMV |
|---|---:|---:|---:|---:|---:|
| Up 或 Gate | 472.5 | 468.83 | 416.38 | 379.81 | 1.23× |
| Down | 459.2 | 460.86 | 426.06 | 341.37 | 1.35× |
| LM Head | 23460.8 | 25647.60 | 16440.10 | 13702.40 | 1.87× |

## SmolLM2-135M-Instruct FP32

同一进程内两个独立上下文共享一份计划，两边均开启分段计时，按轮交换调用顺序。沿用 P8 的固定 token、容量 72、块大小 32。每个长度每进程预热一次后测四轮，每轮 prefill 后强制输入 8 个 token。每次返回完整词表后执行逐字节比较，差异立即报错。三个进程记录的 324 对输出（27 个位置组合，各重复 12 次）共 15,925,248 个 logits 全部一致。

| 前缀 | prefill 旧→新 ms | decode 旧→新 ms/步 | FFN 投影旧→新 ms/步 | LM Head 旧→新 ms/步 | decode 配对加速 |
|---:|---:|---:|---:|---:|---:|
| 1 | 82.09→61.30 | 78.92→59.50 | 41.38→32.24 | 21.13→11.82 | 1.28× |
| 15 | 239.34→232.96 | 78.80→60.50 | 40.93→32.16 | 21.89→11.87 | 1.32× |
| 64 | 885.71→871.00 | 79.14→60.66 | 41.43→31.53 | 20.08→11.83 | 1.32× |

step=0 为 prefill，step=1…8 在每轮内取算术平均。耗时列分别取 12 轮中位数，加速列取各轮旧耗时除以新耗时的中位数。36 轮 decode 均提速。多行 prefill 的 FFN 仍用 GEMM，15 和 64 token 的整段收益较小。以上为单请求前向调用，模型加载与 logits 比较在计时外。

## 复现

沿用 P9.1 构建目录，在开发者 PowerShell 运行。原始数据位于本目录的 micro1–3.csv 和 model1–3.csv。

```powershell
cmake --build build-decode-native --target tinyinfer_projection_bench tinyinfer_mpfx_profile
foreach ($trial in 1..3) {
    ./build-decode-native/benchmarks/tinyinfer_projection_bench.exe | Set-Content -Encoding ascii "build-decode-native/micro$trial.csv"
    if ($LASTEXITCODE) { throw "projection mismatch" }
    ./build-decode-native/benchmarks/tinyinfer_mpfx_profile.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf --compare-gemv | Set-Content -Encoding ascii "build-decode-native/model$trial.csv"
    if ($LASTEXITCODE) { throw "model mismatch" }
}
```
