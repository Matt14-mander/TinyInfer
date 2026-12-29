# P7 单序列分块 prefill

以 [P6](../mpfx-cpu/README.md) 的 1571c2a 为历史基线。沿用相同机器、SmolLM2-135M-Instruct FP32 MPFX、命令、输入序列、预热和统计方法，重新构建后运行三个进程。对照程序新增可选的第二个参数 chunk_size，默认 32，传 1 可在当前实现上逐行执行。原始数据见 [run1](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-chunked/run1.csv)、[run2](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-chunked/run2.csv)、[run3](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mpfx-chunked/run3.csv)。

本次 324 行、15,925,248 个 logits，最大绝对误差 8.2016e-5，平均绝对误差 1.1839e-5，超限 0，Top-1 一致 324/324。15 token 使用一个短块，64 token 使用两个完整块。合成模型回归补充了多块加尾块、不同位置编码、失败重试及各个 prompt 切分。

| Prompt | P6 TinyInfer prefill ms | P7 TinyInfer prefill ms | 历史加速比 | 同轮 MiniPrefix prefill ms | P7 TinyInfer prefill tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 79.443 | 63.768 | 1.25× | 65.550 | 15.68 |
| 15 | 800.003 | 179.374 | 4.46× | 177.211 | 83.62 |
| 64 | 3290.036 | 594.684 | 5.53× | 697.934 | 107.62 |

| Prompt | P6 TinyInfer decode ms | P7 TinyInfer decode ms | 同轮 MiniPrefix decode ms | P7 TinyInfer / MiniPrefix 单步 P95 ms |
|---:|---:|---:|---:|---:|
| 1 | 72.512 | 68.026 | 67.083 | 165.387 / 176.162 |
| 15 | 69.321 | 67.177 | 66.317 | 142.105 / 128.318 |
| 64 | 68.645 | 65.069 | 66.012 | 210.686 / 216.051 |

两个版本分时运行，未锁频。第三轮两个引擎都出现较慢的单步，全部保留。64 token 的 TinyInfer P95 从 102.267 ms 上升到 210.686 ms，MiniPrefix 从 95.895 ms 上升到 216.051 ms。现有结果支持多行 prefill 明显提速，不能据此归因尾延迟变化或认定 decode 稳定提速。

容量 72、H=576、F=1536 时，每个上下文的 FP32 临时数据由 22,080 字节增加到 688,704 字节。KV 不变。块内复用 attention 行缓冲，所有块完成后仅投影最后一行 logits。该分块策略位于同步 CPU 调用内部，不涉及跨请求调度。

复核数据可在仓库根目录运行：

```sh
python miniprefix/benchmarks/mpfx_summary.py docs/benchmarks/mpfx-chunked/run1.csv docs/benchmarks/mpfx-chunked/run2.csv docs/benchmarks/mpfx-chunked/run3.csv
```
