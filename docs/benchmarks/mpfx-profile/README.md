# P8 · SmolLM2 CPU 算子耗时

基于 P7（965faca），i9-13980HX、Windows、MSVC 19.43、Release、native arch。沿用 [P7](../mpfx-chunked/README.md) 的 SmolLM2-135M-Instruct FP32 MPFX、固定 token 序列、容量 72 和块大小 32。单序列同步 CPU 计算。每个进程每种长度预热一轮，随后测四轮，三份独立记录为 [run1](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-profile/run1.csv)、[run2](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-profile/run2.csv)、[run3](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-profile/run3.csv)。

## 结果

下表为启用计时后的阶段占比（%）。每轮 prefill 计一次，decode 汇总连续 8 步后求占比，再对 12 轮分别取中位数。各列中位数之和不保证为 100%。Softmax 已包含在 Attention 内。

| Prompt | 阶段 | QKV | RoPE | Attention（其中 Softmax） | 输出投影 | Up + Gate | 激活 | Down | LM Head | RMSNorm |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | prefill | 11.12 | 0.23 | 0.98 (0.40) | 6.32 | 38.22 | 0.87 | 18.02 | 21.48 | 0.36 |
| 1 | decode | 11.35 | 0.27 | 1.19 (0.44) | 6.51 | 37.82 | 0.99 | 17.94 | 22.55 | 0.38 |
| 15 | prefill | 12.43 | 0.83 | 5.50 (1.96) | 7.20 | 38.70 | 4.82 | 19.65 | 8.26 | 1.54 |
| 15 | decode | 11.33 | 0.28 | 1.65 (0.48) | 6.49 | 37.81 | 0.98 | 17.89 | 22.51 | 0.38 |
| 64 | prefill | 11.72 | 0.91 | 10.15 (2.64) | 7.03 | 41.10 | 5.38 | 19.20 | 2.09 | 1.73 |
| 64 | decode | 11.17 | 0.28 | 3.23 (0.61) | 6.34 | 37.20 | 0.93 | 17.69 | 22.14 | 0.36 |

64 token 的 prefill 分为 2 块、60 次层批量计算。decode 每步仅一行、30 次层计算。优先分别测量 32 行和 1 行的 FFN 投影，比较矩阵分块、权重布局和 SIMD 吞吐。单步还应测量 576×49152 的 LM Head。变长 attention 在此短上下文范围内占比随长度上升，不能外推到长上下文。

64 token 场景中，预填充和解码的 embedding 搬运及工作区视图准备分别占 0.010% 和 0.009%，输出分配及清零占 0.015% 和 0.037%，残差占 0.365% 和 0.341%。权重访问和 KV 写入计入所属算子。这里没有测量硬件带宽、缓存缺失或全部堆分配，无法仅凭墙钟时间断定受算力还是内存限制。

## 观察开销与校验

两个独立上下文共享计划，按轮交换计时开关的执行顺序。模型加载、上下文创建、预热、结果校验和采样均不在调用时间内。324 对实际测量的输出逐字节相同。下表为调用毫秒中位数，decode 先取每轮 8 步均值。配对变化为逐轮 (开启/关闭 − 1) 的中位数。负数反映测量波动，不能解释为计时加速。

| Prompt | 阶段 | 关闭 ms | 开启 ms | 配对变化 |
|---:|---|---:|---:|---:|
| 1 | prefill | 60.126 | 60.064 | −0.30% |
| 1 | decode | 58.964 | 61.096 | +2.52% |
| 15 | prefill | 134.926 | 134.334 | −0.44% |
| 15 | decode | 52.734 | 52.567 | −1.01% |
| 64 | prefill | 521.254 | 522.932 | +0.18% |
| 64 | decode | 55.216 | 56.356 | −0.35% |

## 使用与复现

```cpp
tinyinfer::cpu::DecodeProfile profile;
auto first = ctx.prefill(ids, &profile);
auto next = ctx.decode(token, &profile); // 成功后覆盖上一份统计
```

省略指针时不读取内部时钟。各项为本次调用内的累计纳秒，失败时不覆盖调用方的统计。计时边界会包含相邻的视图和循环开销。外层时间扣除不重叠阶段后的剩余时间记为 other。

```powershell
cmake -S . -B build-decode-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-decode-native --target tinyinfer_mpfx_profile
1..3 | ForEach-Object {
    ./build-decode-native/benchmarks/tinyinfer_mpfx_profile.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf | Set-Content -Encoding utf8 "build-decode-native/profile$_.csv"
    if ($LASTEXITCODE -ne 0) { throw "profiling failed" }
}
python benchmarks/mpfx_profile_summary.py build-decode-native/profile1.csv build-decode-native/profile2.csv build-decode-native/profile3.csv
```
