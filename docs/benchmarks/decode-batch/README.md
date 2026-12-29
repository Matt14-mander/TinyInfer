# P11.6.1 · W8A8 多请求 Decode 批量事务

## 接口与执行顺序

Dense 和分页 W8A8 Runner 都实现 `append_decode_batch`。输入为有序的
`{request_id, token}` 列表，输出为同序、独立持有的 FP32 logits。
Engine 沿用 Scheduler 的顺序与预算，只组合连续的 Decode 行。单行、混合 Prefill、
重复 ID、未建立历史或已满上下文等情况不进入批量执行。返回空 optional 时允许逐行回退。
Python 可用 `NativeEngine.decode_batch_stats()` 查看批次、行数和回退次数。

1. Runner 校验请求并预分配独立输出。分页后端调用 KVManager::prepare_decode_batch，
   一次规划增长页和 COW 峰值。空间不足时不做试探性淘汰。已经应用的 LRU 淘汰在失败后仍然生效。
2. [DecodeBatchWorkspace](../../../src/backend/cpu/incremental_decode.cpp) 校验同一计划和执行配置。
   逐行执行时借用首个上下文的层内临时张量与量化工作区，分别使用各行的 KV、绝对位置和工作计数。
   各请求仍保留自己的单请求工作区。批次内不并发访问同一组暂存数据。
3. 每行先接收自己的事务，必要时复制共享尾页，执行 Transformer 并写入共享归一化结果。
   全部行完成后逐行执行 LM Head 和有限值检查。所有行通过后才发布 KV 和长度。
   失败时逆序回滚已接管的行，Runner 清理其余预留页。已执行的投影、复制计数不回滚。
4. Engine 按原顺序采样并发布前缀。事务边界是一次 Decoder 批量调用，不包括后续缓存发布、
   事件投递或一整个 Engine step。意外执行异常继续沿用既有 Engine 错误处理。

共享工作区按批量高水位保留两个 FP32 张量，形状为 [B, hidden] 和 [B, vocabulary]。
同规格的后续批次无需重新分配这两个 Tensor。调用 Runner::clear 释放它们。
CPU 底层返回的指针只在下次调用前有效，Runner 返回的向量已独立复制。
本阶段保持逐行 GEMV，尚未合并为跨请求 GEMM。未进行吞吐加速验收。

## 数值验收

SmolLM2-135M-Instruct，G64 W8A8，四线程，context=96。取英文、中文和 Python 的
96 Token 序列，共用前 17 个 Token，分别从 19、24、31 Token 的历史开始。
每步轮换输入顺序，先执行 65 批三行，再执行 7 批两行。每条路径共 72 批、209 行。
逐行对照独立的同计划 Dense Runner，校验全部 49,152 个 FP32 logits 的原始字节。
分页路径每页 7 Token，先命中 17 Token 前缀，包含 3 Token 共享尾页。
逐步发布新历史并核对命中、复制、回退与释放计数。

[逐位置记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/decode-batch/positions.csv) 的位置从 1 开始。Windows 和 WSL Ubuntu 22.04 分别通过
Dense 209/209 和 Paged 209/209。两个平台分别与本平台的逐请求执行对照。
额外以 Windows Worker 重放三个请求，各输出 8 Token。单请求和批量生成 ID 一致，
两者均复用 51 Token，执行 21 次 COW。批量组 7 批 21 行，无回退。

回归覆盖同规格工作区复用、输出生命周期、第二行事务启动与执行失败、替换 Token 重试、
共享尾页工作空间不足时回退、输入顺序轮换、Engine 调度和清理。

## 复现

按 [W8A8 Runner](../quantized-runner/README.md) 准备模型并启用基准目标。
在项目根目录运行以下 PowerShell 命令。

```powershell
cmake --build build-decode-native --target miniprefix_quantized_compare
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt batch | Set-Content build-decode-native/p1161.csv -Encoding ascii
if ($LASTEXITCODE) { throw "batch mismatch" }
```
