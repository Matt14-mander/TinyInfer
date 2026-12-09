# CPU 增量解码基线

在 i9-13980HX、MSVC 19.43、Release、native arch 下运行。使用固定种子的合成单层单头权重，V=256，F=4H，容量为 prompt 长度加 8。每个进程预热两轮，测量 11 轮，取中位数。三个版本各运行三个进程，按 ABC、CAB、BCA 顺序执行，表中取进程中位数。单位为微秒。

每格依次为 A（232dca4 加基准）、B（复用工作区，attention 仍用 matmul_out）、C（最终版，直接调用 matmul_strided 读取 KV）。恢复 B 时将两次 matmul_strided(lhs, rhs, out) 换为 ops::matmul_out(out, lhs, rhs)。修改 DecodeContext 布局后需重编译调用方。

| H | prompt | 工作区字节 | prefill 整段 A/B/C | decode 每步 A/B/C | C 每步完整重算 |
|---|---|---|---|---|---|
| 32 | 8 | 1664 | 116.2 / 72.2 / 70.8 | 17.79 / 10.54 / 10.46 | 114.8 |
| 32 | 64 | 2112 | 1010.2 / 605.1 / 564.5 | 20.29 / 12.38 / 11.26 | 616.2 |
| 32 | 256 | 3648 | 4567.1 / 3520.2 / 3012.1 | 25.79 / 20.26 / 17.85 | 3057.8 |
| 128 | 8 | 6272 | 216.8 / 197.5 / 183.9 | 30.61 / 28.77 / 26.36 | 292.4 |
| 128 | 64 | 6720 | 2015.7 / 1796.7 / 1684.8 | 40.77 / 38.14 / 32.44 | 1780.1 |
| 128 | 256 | 8256 | 12352.6 / 11954.8 / 10015.7 | 84.16 / 87.60 / 72.51 | 10378.2 |

每轮从空上下文 prefill，连续追加 8 个固定 token，报告每轮 8 步均值的中位数。重算使用另一个上下文逐步 reset 并 prefill 全部已知 token，仅投影最后一行 logits。计时排除建图、打包权重、创建上下文、reset 和校验。每步核对 logits，并检查增量路径只投影 prompt + 8 行 KV。重算使用同一 decoder，独立数值验证见增量解码测试中的完整 Graph 和 ONNX golden。

工作区字节为上下文创建时分配器请求的字节减去两份 KV。三个版本通过上下文分配器每轮都请求 9 次输出内存。旧版每个 token 的 14 个中间 Tensor 输出另走默认分配器（按源码统计），计数器看不到它们。最终版复用这些输出，并消除每步两次动态 KV 打包。布局、迭代器等仍可能分配堆内存。

H=128、prompt=256 时，仅复用工作区的单步中位数略有上升，取消打包后才低于 A。小样本结果仅适用于这些合成形状，不能外推到多层模型或 MiniPrefix。

在已配置编译器的终端运行以下命令。

```sh
cmake -S . -B build-decode-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-decode-native --target tinyinfer_incremental_bench
./build-decode-native/benchmarks/tinyinfer_incremental_bench
```
