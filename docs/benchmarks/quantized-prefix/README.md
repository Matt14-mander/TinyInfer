# P11.5 · W8A8 精确前缀共享和写时复制

## 使用方式

复用同一个 Worker。Python 的 `NativeEngine` 选择 `backend="cpu-w8a8-paged"`，
配置 `block_tokens=16, kv_blocks=32, prefix_cache_blocks=24`。C++ 入口为
`make_paged_quantized_cpu_runner(model, scheduler, {16,32,24})`。
缓存容量以页引用计，取值从 0 到物理页数，0 为默认关闭。Dense 后端不参与共享。
缓存按 Token ID 完全匹配，同一 Worker 中的请求共享缓存，未做租户隔离。

- Engine 提交时按最坏长度预约，KVManager 固定已命中的完整页租约，多个请求对同一完整页只计一次物理容量。
  部分页仍按独立写入预留。取消或失败后释放未执行的预约和租约。
- 首次执行时从精确前缀索引恢复实际页表，空 DecodeContext 从所持存储读取历史长度。
  复用最多到输入倒数第二个 Token，保留至少一行用于生成 logits。后续追加使用绝对位置。
- Engine 在完整 prompt 和后续每步追加成功后发布已计算历史。最后采样但尚未执行的 Token 不入缓存。
  释放请求不会删除仍受缓存持有的页。可调用 clear_prefix_cache() 主动清空缓存。
- 共享尾页写入前为其分配私有页，复制所有层的有效 K/V 行。已有 K 已完成 RoPE。
  原页引用直到成功提交才归还，追加失败时恢复原页表和长度，释放新页。
  复制计数记录实际工作，包含失败后回滚的复制。沿用 KVManager 的 LRU 淘汰和容量不足处理。

## 真实双轮回放

Windows MSVC Release native，i9-13980HX，SmolLM2-135M-Instruct W8A8 G64，
四线程，FP32 KV，96 Token 上下文，页长 16，物理池 32 页，启用时缓存 24 页。
冻结语料前 3 段各运行两种历史长度，轮换三种缓存状态。每轮固定生成 8 Token，
关闭提前 EOS。首次输入为 55 或 57 Token，第一轮已提交历史为 62 或 64 Token。
第二轮输入包含完整第一轮输入、8 个生成 ID 和 8 个新 Token。关闭与冷缓存使用同一输入重放，
冷缓存先清空，热缓存先执行首轮。各条件生成 ID 一致。每次清空后检查无残留页。

[18 条第二轮记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/quantized-prefix/runs.csv) 的各项中位数。TTFT 自提交至首个事件，TPOT 为余下七个间隔均值，
输出速率包含 TTFT，排除加载和首轮构建缓存。复制耗时为本请求所有尾页复制的总和。

|已提交历史|状态|复用|计算|TTFT ms|TPOT ms|输出 tok/s|COW 页|复制 ms|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|62|关闭|0|78|261.45|19.45|19.75|0|0|
|62|冷|0|78|268.07|20.25|19.20|7|0.823|
|62|热|62|16|56.19|21.15|40.12|8|0.972|
|64|关闭|0|80|271.39|18.98|19.36|0|0|
|64|冷|0|80|272.31|18.05|19.17|7|0.929|
|64|热|64|16|40.50|17.72|47.86|7|0.960|

热缓存相对关闭时 TTFT 分别减少约 78.5% 和 85.1%。62 Token 热缓存需要额外复制 14 行，
增加 645,120 字节。冷缓存也会写入历史快照，后续七次 Decode 需要保护上一步共享的尾页。
收益集中在 Prefill，TPOT 没有稳定改善。每档只有三份语料，不能代表持续到达时的饱和吞吐。

## 数值回归

每页 7 Token，双分支分别恢复 42 和 47 个 Token。每段文本有 96 个单步、
51 个分块端点、54 个完整页恢复位置和 49 个部分页恢复位置。
Windows 和 WSL Linux 各通过 750 次完整 logits 对照，其中各 309 次发生在前缀恢复后。比较的是各自平台内与单线程 Dense 的逐字节一致性。
[位置记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/quantized-prefix/positions.csv) 中的四个结果列对应上述四条路径。
额外检查 6 次命中、267 个复用 Token、6 次 COW，以及清空后的物理页释放。
Windows CTest 64/64，WSL Ubuntu 22.04 相关测试 8/8，MiniPrefix Python 35/35。

## 复现

按 [W8A8 Runner](../quantized-runner/README.md) 构建 Worker 和对照程序，从仓库根目录执行。

```powershell
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
python -B -m miniprefix.benchmarks.quantized_prefix build-decode-native/miniprefix/miniprefix_worker.exe $model build-decode-native/p115.csv
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe $model docs/benchmarks/int4-objective/samples.txt prefix | Set-Content build-decode-native/p115positions.csv -Encoding ascii
if ($LASTEXITCODE) { throw "prefix mismatch" }
```
