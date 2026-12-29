# P11.4.2 · W8A8 分页 KV 与 Dense 复核

本文记录 P11.4.2 的 Gather 实现。W8A8 前缀缓存已在 [P11.5](../quantized-prefix/README.md) 开放。从 [P11.4.3](../segmented-attention/README.md)
起，分页 Worker 默认使用分段计算，Gather 仅供基准和回归对照。

## 使用

从仓库根目录执行，按 [W8A8 Runner](../quantized-runner/README.md) 准备本地模型。
默认 `cpu-w8a8` 继续走 Dense。分页路径显式使用 `cpu-w8a8-paged`。

```powershell
$dir = "build-miniprefix-models/smollm2-135m-instruct"
$worker = "build-decode-native/miniprefix/miniprefix_worker.exe"
python -B -m miniprefix.apps.generate --worker $worker --model-dir $dir --backend cpu-w8a8-paged --block-tokens 7 --kv-blocks 28 --context 96 --prompt "How does attention work?"
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe "$dir/model.mpf" docs/benchmarks/int4-objective/samples.txt paged
```

C++ 调用 `make_paged_quantized_cpu_runner(model, scheduler, KvCacheConfig{7,28,0})`。
分页后端使用页数预算，拒绝 Dense 字节预算和非零前缀缓存容量。直接诊断 create 为完整上下文预约，
Engine 为 prompt 长度加最大输出长度减一预约，最后采样的 Token 不写入 KV。

## 存储与事务

- [PagedDecoderPool](../../../miniprefix/src/backend/cpu/paged_decoder_kv.cpp) 在一个串行 Runner
  内持有共享的 K 和 V 张量。KVManager 维护请求的逻辑页表、物理页引用、Token 历史与预约。
  每个张量按物理页、层、页内位置、KV 宽度排列。通过 KVManager::offset 得到元素偏移。
- 准入按请求最大长度向上取整到页，尚未计算时只占逻辑预算。Decoder 校验输入后将真实 Token
  交给 prepare_append，完整追加所需物理页在第一层投影前一次性取得。物理容量不足时不执行投影。
- write_limit 在页边界切块，K/V 投影和 RoPE 直接写物理视图。一个外部 append 只提交一次。
  最终 logits 有限值校验通过后同时推进历史。异常时 Append 析构归还新增页，旧尾页仅未提交区域
  可能被改写，重试先覆盖后读取。reset 释放已写页并保留请求预约，销毁上下文释放请求和预约。
- 当前注意力读取连续视图。首个逻辑页直接读取，跨页后按因果可见长度收集到共享的单层工作区。
  每层每块仅收集一次各可见行。长历史 Decode 仍需复制可见 KV，后续分段 Attention 可消除这项开销。
  本阶段不启用共享尾页、前缀复用或跨请求并行执行。
- kv_reserved_bytes 是预分配物理池的总字节数，空闲后仍保留。live_kv_bytes 只计算已占用页。
  两项均不含权重与工作区。跨页工作区最多占用
  `2 × min(context, block_tokens × max_blocks) × kv_width × sizeof(float)` 字节，全池共用一份。
  SmolLM2 在 context=96 且池容量充足时为 144 KiB。

## 正确性

Windows MSVC Release native，SmolLM2-135M-Instruct G64 W8A8，四线程。
两个请求交替执行，每页 7 Token，28 页。英文、中文和 Python 各 96 Token，
与单线程 Dense 独立 Decoder 比较 288 次单步及 153 次分块端点的完整 49,152 维 logits，
全部逐字节一致，峰值 28 页。[逐位置记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/paged-decoder/paged.csv) 中 chunk_checked 标记额外检查。

另用 Worker 对 [P11.3](../dense-serving/README.md) 同一批 8 个请求运行 14 页池，
每个请求输入 32、固定输出 12 Token。96 个生成 ID 全部匹配，实际计算 344 Token。
峰值 13 页，结束后活动请求和占用页均为 0。预约上限和实际峰值可不同。

Windows CTest 64/64，WSL Ubuntu 22.04 相关 CTest 7/7，MiniPrefix Python 35/35。
覆盖两个请求交错取得非连续页、跨页失败后替换输入重试、逻辑预约和物理不足、
超出事务范围的写入、上下文创建失败、取消、清空、reset 与未提交事务析构。

## Dense 性能复核

使用同一台 i9-13980HX 上保留的 P11.3 和 P11.4.1 Worker。每档槽位新旧进程同时常驻，
逐个执行，模型加载和启动校准完成后将各进程限制在逻辑 CPU 0、2、4、6。
每进程先运行一整批预热，随后交替顺序执行六对突发，每批 8 个请求。
沿用 P11.3 的 32 输入、12 输出、context=96、batch=4、token_budget=32、chunk=16。
每步读取 STEP_STATS。Decode 列只统计没有 Prefill 的 step，按实际 Decode Token 数加权，
包含 Worker IPC 与调度。TTFT 从同一批首次提交开始计算。吞吐为总输出除以累计突发时长。
启动校准不在亲和性限制范围内，无法据此单独归因到算子或虚函数。

```powershell
$old = "build-decode-native/p113-worker.exe"
$prev = "build-decode-native/p1141-worker.exe"
python -B -m miniprefix.benchmarks.dense_recheck $old $prev "$dir/model.mpf" recheck.csv --mask 0x55
python -B -m miniprefix.benchmarks.dense_recheck $old $worker "$dir/model.mpf" recheck2.csv --mask 0x55
python -B -m miniprefix.benchmarks.dense_recheck $worker $old "$dir/model.mpf" recheck3.csv --mask 0x55
```

原始记录中 old、new 分别对应命令的第一、第二个 Worker 参数。
[原始版本复测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/paged-decoder/recheck.csv) 对比 P11.3 与 P11.4.1。
[当前版本正序](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/paged-decoder/recheck2.csv) 和 [反序](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/paged-decoder/recheck3.csv) 对比 P11.3 与当前 Dense。
第三组汇总前需交换 old、new 标签。

下表每格从同轮 P11.3 到目标版本，延迟为平均毫秒。P11.4.1 每档每版本 48 个请求，
当前 Dense 合并两组相反启动顺序，每档每版本 96 个请求。

|目标|槽位|输出 tok/s|吞吐变化|Decode ms/token|TTFT ms|TPOT ms|
|---|---:|---:|---:|---:|---:|---:|
|P11.4.1|1|53.92 → 53.27|−1.21%|12.16 → 12.08|867 → 882|12.25 → 12.17|
|P11.4.1|2|57.63 → 56.81|−1.43%|11.21 → 11.43|803 → 801|22.51 → 22.95|
|P11.4.1|4|55.79 → 54.85|−1.69%|11.51 → 11.38|720 → 733|53.09 → 53.58|
|P11.4.2|1|53.26 → 51.12|−4.03%|12.35 → 12.96|867 → 931|12.46 → 13.07|
|P11.4.2|2|50.86 → 52.89|+3.98%|12.93 → 12.40|909 → 860|25.97 → 24.91|
|P11.4.2|4|57.30 → 55.75|−2.72%|11.06 → 11.61|699 → 720|51.38 → 53.28|

固定亲和性并复用常驻进程后，P11.4.1 四槽未复现此前 7.83% 的降幅，但三档吞吐仍略低。
当前 Dense 一槽和四槽的下降在纯 Decode 步中也可见，两槽方向相反。
当前正序单槽吞吐下降 8.22%，合并反序后降幅收窄。不能认定回退已经消除，
也没有证据将差异单独归因到存储抽象。此处没有测量分页路径的性能。
