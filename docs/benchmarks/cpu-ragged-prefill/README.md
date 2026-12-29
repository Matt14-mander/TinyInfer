# P11.7.1 · W8A8 跨请求变长 Prefill

`cpu-w8a8` 和 `cpu-w8a8-paged` 使用预交错 INT8 权重和 INT8 LM Head 时自动启用。
原有调度、Token 预算和分块长度仍由 Engine 控制。单请求沿用逐请求路径，纯 Decode
沿用原有批量 Decode，含 Prefill 的多请求批次进入变长投影。FP32 Head 配置保留回退。

## 行映射与计算

`DecodeBatchWorkspace::prefill` 同步借用每个请求的一段连续 Token，按输入顺序拼接。
`DecodeBatchProfile::offsets` 记录成功批次的行边界，含末尾哨兵。以三个请求为例。

| 请求 | 已有历史 | 新增 Token 数 | 矩阵行区间 | RoPE 位置 | 送入 LM Head 的行 |
|---|---:|---:|---|---|---:|
| B | 3 | 6 | [0,6) | 3–8 | 5 |
| C | 0 | 1 | [6,7) | 0 | 6 |
| A | 3 | 2 | [7,9) | 3–4 | 8 |

本例 offsets 为 `[0,6,7,9]`。矩阵行 r 属于满足 `offsets[i] <= r < offsets[i+1]`
的请求 i，位置为其历史长度加 `r - offsets[i]`。Q/K/V、O、Up/Gate、Down 在各层共享
9 行 W8A8 投影，无填充。Attention 按请求处理，根据可连续写入的 KV 行数拆分，
每个查询只能看到本请求的历史和截至当前位置的输入。已有前缀不再投影或旋转。
最后将各请求末行原地压紧，只对 3 行执行末层归一化和 LM Head。

矩阵暂存区和 logits 缓冲区共用原有 Decode 工作区，分别按 Token 数和请求数扩容。
返回值按请求顺序排列，底层指针有效至下次调用。Runner 在提交之前为调用方分配独立结果。
此阶段未优化 Prefill Attention 并行度，未建立性能提速结论。

## 事务与可观测性

- 重复请求、空片段、非法 Token、越界长度、无历史 Decode 或多 Token Decode 会在 Runner
  预检时拒绝。Paged 路径先用 KVManager 为整批准备物理页及部分页 COW，再逐请求校验
  已预约的序列和 Token 快照。全部事务就绪后才执行第一层。
- 先校验所有输出的有限性，再按请求顺序提交。异常时回滚已接管的事务并清理剩余预约。
  空间准备阶段已发生的 LRU 淘汰沿用原有语义。模型计算不发布前缀，发布仍由 Engine
  按请求顺序完成。若前一个请求可能影响后一个请求的缓存查找，Engine 先结束当前组，
  因而开启前缀缓存时，新请求的首个分块可能仍逐个执行。
- `NativeEngine.prefill_batch_stats()` 提供纯 Prefill 和混合批次数、其中的 Prefill 与
  Decode Token 数及回退次数。纯 Decode 仍单独计入 `decode_batch_stats()`。

## 真实模型验收

SmolLM2-135M-Instruct，G64 W8A8，四线程，模型 SHA-256
`fe826f487690854ac806197b60edffc2c76c6c446eede6b188e47763deae7aef`。
输入来自 [samples.txt](../int4-objective/samples.txt) 的前八段文本。
每种布局运行 5 个纯 Prefill 批次、4 个混合批次、1 个纯 Decode 批次，B=8。
第一轮长度为 1、2、4、7、8、13、17、33，后续轮次调整输入顺序并继续追加。
分页场景四个请求各复用 17 个 Token，覆盖两种非整页尾部的写时复制。
逐请求 Dense Runner 使用相同历史、输入和阶段作为参考。

| 平台 | Dense | 7 Token/页 | 16 Token/页 |
|---|---:|---:|---:|
| [Windows MSVC](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-ragged-prefill/windows.csv) | 80/80 | 80/80 | 80/80 |
| [WSL Ubuntu 22.04 GCC](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-ragged-prefill/linux.csv) | 80/80 | 80/80 | 80/80 |

每个平台包含 180 行 Prefill 片段末尾和 60 行 Decode logits。每行 49,152 个 FP32 值
均与本平台的逐请求结果逐位一致。CSV 的 history 为追加前历史长度，end 为追加后长度。
另在 Windows Worker 先发布 17 Token 前缀，再以 8 Token 分块追加四段长度为 12、20、
27、35 的后缀，累计复用 68 Token。实际执行 1 个纯 Prefill、3 个混合、4 个纯 Decode
批次，无回退。全部 24 个生成 Token 与单请求 Dense 调度一致，清缓存后物理页归零。

Windows CTest 64/64，Linux 核心 CTest 9/9，Python 42/42。回归还覆盖第二个请求开始
或读取失败、准备快照不匹配、COW 后回滚、内存分配失败与重试、容量不足、工作区复用
以及 Engine 命中同一部分页前缀后的分块追加。

## 复现

打开 TINYINFER_BUILD_BENCHMARKS，使用已配置好的构建目录。Linux 将可执行文件路径
换为对应构建目录的 miniprefix/miniprefix_quantized_compare。

```powershell
cmake --build build-decode-native --target miniprefix_quantized_compare
build-decode-native/miniprefix/miniprefix_quantized_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt prefill
ctest --test-dir build-decode-native --output-on-failure
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
```
