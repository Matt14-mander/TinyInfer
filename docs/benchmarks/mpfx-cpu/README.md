# SmolLM2 双引擎 CPU 基线

TinyInfer 在 15 和 64 token 的 prefill 上分别耗时约为 MiniPrefix 的 5.09 和 5.10 倍。64 token 的 decode 单步中位指标接近，不能由此断言任一引擎稳定领先。

## 环境与数值对照

基于 c6541d0，i9-13980HX、Windows、MSVC 19.43、Release、native arch，默认 CPU 调度。使用同一个 SmolLM2-135M-Instruct FP32 MPFX0001 文件，模型 revision 为 12fd25f77366fa6b3b4b768ec3050bf629380bac。30 层，9 个 Query 头、3 个 KV 头，词表 49152。单序列容量 72，TinyInfer 使用紧凑连续 KV，MiniPrefix 使用 5 个 16 token 页，关闭前缀缓存。直接调用 CPU runner，绕过调度器。

固定 token 为 (1 + 123i + 17i²) mod 49152，i 从 0 开始。每次比较 prefill 最后一行以及随后强制输入相同 token 的 8 个 decode 位置。长度 1 覆盖从首个位置开始的逐步计算，长度 15 在解码时跨页，长度 64 从整页边界继续。两个引擎共享权重解析和部分数学内核，因此该对照验证实现间一致性，不能代替外部模型参考。

每个进程每种长度预热一次，随后交替调用顺序测 4 轮。预热也执行校验但不进入 CSV。每行检查完整词表的有限性、Top-1 及逐元素误差 |TinyInfer − MiniPrefix| ≤ 0.001 + 0.0001 × |MiniPrefix|。任一超限或 Top-1 不同均返回非零。3 个进程共 324 行（27 个输入位置组合重复 12 次），15,925,248 个标量，超限 0，Top-1 一致 324/324。最大绝对误差 8.2016e-5，平均绝对误差 1.1839e-5。

## 性能

只计模型调用至返回完整 logits，排除加载、首次权重打包、创建和释放序列、比较、采样、分词与排队。Prefill 为 12 轮整段中位数，decode 为每轮 8 步平均值的中位数，P95 为 96 个单步按最近秩取值。吞吐为对应 token 数除以中位耗时，不表示服务饱和吞吐。

| 前缀 | 引擎 | Prefill ms | Prefill tok/s | Decode ms/步 | 单步 P95 ms | Decode tok/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | TinyInfer | 79.443 | 12.59 | 72.512 | 119.380 | 13.79 |
| 1 | MiniPrefix | 90.900 | 11.00 | 67.789 | 126.989 | 14.75 |
| 15 | TinyInfer | 800.003 | 18.75 | 69.321 | 99.955 | 14.43 |
| 15 | MiniPrefix | 157.230 | 95.40 | 63.528 | 114.565 | 15.74 |
| 64 | TinyInfer | 3290.036 | 19.45 | 68.645 | 102.267 | 14.57 |
| 64 | MiniPrefix | 644.990 | 99.23 | 69.788 | 95.895 | 14.33 |

TinyInfer 的 DecodeContext::append 对每个 token 遍历全部层，MiniPrefix 的 CpuRunner::append 按层对整段 prompt 做矩阵投影。后者能在多个输入行间复用权重。优先试验分块 prefill，保持因果可见范围、RoPE 位置和失败回滚，再用同一组输入复测。这里未单独计时各算子，不能把全部差距归因于某个内核或 KV 布局。

## 复现

在仓库根目录的开发者 PowerShell 执行。模型文件需在本地准备好。三份原始记录为 [run1](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-cpu/run1.csv)、[run2](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-cpu/run2.csv)、[run3](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-cpu/run3.csv)。

```powershell
cmake -S . -B build-decode-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-decode-native --target tinyinfer_mpfx_compare
1..3 | ForEach-Object {
    ./build-decode-native/miniprefix/tinyinfer_mpfx_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf | Set-Content -Encoding utf8 "build-decode-native/run$_.csv"
    if ($LASTEXITCODE -ne 0) { throw "comparison failed" }
}
python miniprefix/benchmarks/mpfx_summary.py build-decode-native/run1.csv build-decode-native/run2.csv build-decode-native/run3.csv
```
