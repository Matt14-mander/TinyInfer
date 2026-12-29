# P9.1 · SmolLM2 单线程 FP32 GEMV / GEMM

基于 1411317，i9-13980HX、Windows、MSVC Release、native arch，运行时报告 8 个 FP32 SIMD lane。测试直接调用 CPU decoder 使用的 matmul_packed_simd。使用确定性合成数据和 SmolLM2-135M 的实际投影尺寸。Q/O 为 576×576，K/V 为 576×192，Up/Gate 为 576×1536，Down 为 1536×576，LM Head 为 576×49152。每个形状测一次投影，模型中的 Up 和 Gate 各执行一次。行数 M=1、4、15、32 对应 decode、小批量、短 prompt 和完整 prefill 块。运行时仅投影末行 logits，因此 LM Head 取 M=1。

## 测量方法

输入、输出和权重预先分配，打包耗时排除。每个配置先预热一次，再测七次 sweep，取每次 sweep 的单次调用平均时间的中位数。每种权重先反复访问同一个 packed RHS，再轮换总量至少 64 MiB 的同值独立副本。LM Head 单份已达 108 MiB，只测一个工作集。固定行块和 K 块为 32，列块依次取 32、256。每次测试检查每行四个输出列的独立双精度点积。三次进程按相同顺序执行，取三个进程中位数。原始记录见 [run1](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/projection-cpu/run1.csv)、[run2](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/projection-cpu/run2.csv)、[run3](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/projection-cpu/run3.csv)。

| 单个投影 | M | 默认列块轮换耗时 µs | GFLOP/s | 等效权重 GB/s | 轮换/单份耗时 | 32列/256列耗时 |
|---|---:|---:|---:|---:|---:|---:|
| q_o | 1 | 173.4 | 3.83 | 7.65 | 4.47 | 1.85 |
| q_o | 4 | 265.8 | 9.99 | 4.99 | 4.73 | 1.08 |
| q_o | 15 | 604.0 | 16.48 | 2.20 | 1.23 | 0.98 |
| q_o | 32 | 1136.1 | 18.69 | 1.17 | 1.08 | 0.97 |
| k_v | 1 | 54.7 | 4.05 | 8.09 | 4.67 | 0.98 |
| k_v | 4 | 95.2 | 9.29 | 4.65 | 1.86 | 1.11 |
| k_v | 15 | 199.1 | 16.66 | 2.22 | 1.58 | 1.07 |
| k_v | 32 | 367.5 | 19.26 | 1.20 | 2.21 | 0.97 |
| up_gate | 1 | 472.5 | 3.74 | 7.49 | 3.58 | 1.08 |
| up_gate | 4 | 610.5 | 11.59 | 5.80 | 1.24 | 0.99 |
| up_gate | 15 | 1685.3 | 15.75 | 2.10 | 0.97 | 0.93 |
| up_gate | 32 | 3324.3 | 17.03 | 1.06 | 0.96 | 1.07 |
| down | 1 | 459.2 | 3.85 | 7.71 | 4.14 | 1.08 |
| down | 4 | 645.1 | 10.97 | 5.49 | 1.63 | 2.19 |
| down | 15 | 1611.3 | 16.47 | 2.20 | 1.18 | 1.01 |
| down | 32 | 2983.3 | 18.98 | 1.19 | 1.04 | 0.99 |
| lm_head | 1 | 23460.8 | 2.41 | 4.83 | 1.00 | 1.60 |

GFLOP/s 采用 2MKN FLOP。等效权重 GB/s 采用每次调用一份 FP32 权重的字节数 4KN 除以耗时。两者均为推导值。实验没有读取 DRAM、缓存缺失或指令计数器。默认调度和固定测试顺序引入噪声，小幅差异应配对交错复测。

## 对 TinyInfer 的指导

1. 优先做 M=1 的权重遍历实验。Up/Gate 与 Down 的轮换代价分别为 3.58× 和 4.14×。每个权重的理想计算量为 0.5 FLOP/byte；M=32 时升至 16。结合 [P8 实模计时](../mpfx-profile/README.md)，P9.2 可先试按连续输出列累加多个 SIMD 寄存器，用轮换权重验收，再回到真实 decode 对照 logits 和延迟。
2. LM Head 单次访问 108 MiB，默认列块中位耗时 23.46 ms，改用 256 列后约快 1.60×。可先为这个形状试验独立分派。短 K/V 的 M=1 同一改动为 0.98×，各形状收益有别。微基准受机器负载影响，不能把其绝对耗时直接加到 P8 的整模型数字中。
3. 32 行 FFN 的默认内核约为 17–19 GFLOP/s，轮换和单份权重的吞吐接近。P9.3 应比较跨行寄存器分块，让多行共享加载的 RHS 向量，并同时测试 15 行尾块。当前证据能区分缓存复用敏感性，指令吞吐上限仍需硬件计数或对照内核验证。

## 2026-12-14 的 llama.cpp 参考

按 ggml-org/llama.cpp 的 GitHub 提交历史，12 月 14 日有两项与本实验直接相关的 CPU 更新。[提交历史](https://github.com/ggml-org/llama.cpp/commits)

- 505128b 给 Q4_K 8×8 repack GEMM 加入 AVX-VNNI 路径，作者单独说明 GEMV 和 MSVC 的验证范围。对本项目可借鉴按数据类型、布局、ISA 和行数共同分派，并保留原内核作为数值对照。该整数点积路径适合在量化阶段评估。[PR #33343](https://github.com/ggml-org/llama.cpp/pull/33343)
- 7cb4151 在 s390x 的量化 vec-dot 路径引入预取，作者分开报告 prompt processing 与 token generation，在部分配置观察到生成收益。TinyInfer 可以在轮换工作集上扫预取距离，再用热权重、prefill 和真实 decode 检查收益及回退。上游测量使用不同 CPU 和数据格式。[PR #34580](https://github.com/ggml-org/llama.cpp/pull/34580)

## 复现

```powershell
cmake -S . -B build-decode-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-decode-native --target tinyinfer_projection_bench
1..3 | ForEach-Object {
    ./build-decode-native/benchmarks/tinyinfer_projection_bench.exe | Set-Content -Encoding ascii "build-decode-native/projection$_.csv"
    if ($LASTEXITCODE) { throw "projection benchmark failed" }
}
```
