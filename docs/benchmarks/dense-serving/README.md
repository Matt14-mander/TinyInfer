# P11.3 · W8A8 Dense KV 准入与多请求基线

[逐请求记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/dense-serving/runs.json) · [汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/dense-serving/summary.csv) · [Worker 与模型准备](../quantized-runner/README.md)

## 配置和生命周期

C++ 工厂保留原双参数入口，可传第三参数 `DenseKvConfig{budget_bytes}`。
Python NativeEngine 使用 `dense_kv_bytes`，文本生成命令使用 `--dense-kv-bytes`。
仅 cpu-w8a8 支持。Worker 原位置参数的末尾可在 HISTORY_TTL_MS 后追加预算字节数。
未指定时保持原有行为，零表示没有可分配容量。活动请求仍受 Engine 的 max_batch_size 限制。

单个槽位大小由 DecoderPlan::dense_kv_bytes() 给出。完整 FP32 K/V 按实际上下文上限分配，
短请求也占一个完整槽位。预算只约束 K/V 有效载荷，另需给权重、工作区、进程及分配器预留内存。
例如 96 Token 的 SmolLM2 每槽 4,423,680 字节，预算 8,847,360 字节允许两个上下文。

- 预算不足一槽返回 Impossible。槽位临时占满返回 Wait，沿用 Engine 的 FIFO 等待和无进展保护。
- Ready 时记录 ID 并计入 kv_reserved_bytes。首次执行时将原预约变为实际上下文，不重复收费。
  live_kv_bytes 为已分配部分，peak_kv_bytes 为其历史峰值。诊断请求直接创建时也受预算约束。
- 取消、超时、EOS、长度结束及 shutdown 释放预约或实际上下文。超时按 step 边界判断。
  释放预约不会移除已创建的上下文。创建时分配失败撤销预约，作为请求级容量错误处理。
  追加失败保留 Decoder 已提交历史。Engine 仍对意外 forward 异常执行原有全局失败清理。
- 未引入抢占、分页共享或跨请求计算合并。一个 Runner 由 Engine 串行驱动。

## 性能结果

Windows MSVC Release native，i9-13980HX，SmolLM2-135M-Instruct G64 W8A8，
4 线程 Fixed 和默认 Measured 投影调度。使用冻结语料前八篇各取 32 个输入 Token。
每进程预热一次后集中提交 8 个请求，每请求固定输出 12 Token，禁用 EOS 提前结束。
max_batch_size=4，token_budget=32，prefill_chunk=16，context=96。三轮轮换预算顺序，
每档 24 个请求、288 个输出 Token、264 个相邻 Token 间隔。不同预算和轮次的输出 ID 完全一致。
各轮结束后检查 pending、活跃序列、实际与预约 KV 均归零。

|槽位|峰值 MiB|请求/s|输出 tok/s|平均排队 ms|TTFT P50/P95 ms|平均 TPOT ms|ITL P95/P99 ms|
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|4.22|4.82|57.88|753.65|791.40 / 1595.14|11.62|16.44 / 18.60|
|2|8.44|5.24|62.84|582.08|596.17 / 1304.37|21.18|28.05 / 31.48|
|4|16.88|5.04|60.49|423.04|437.37 / 1194.95|49.66|96.13 / 112.44|

吞吐按总输出除以三轮从首次提交到最后事件的累计时间。TTFT 自客户端发起提交计至收到首 Token，
含本地 IPC 和排队。按 FIFO 等待队列长度变化定位准入 step，用该步开始时间估计排队时长。
TPOT 取首 Token 后所有相邻间隔的平均值，分位数按最近秩计算。计时包含每步生命周期查询，
排除加载、预热和分词。原始时间均为相对每轮开始的纳秒数。

两槽在该负载下的吞吐最高。四槽减少排队，但同一请求两次输出之间还要执行其他请求，
流式输出间隔增加。该实验是单机突发负载，无法据此推断持续到达时的饱和点或最佳部署配置。

## 复现

从项目根目录执行，先按上一阶段说明构建 Worker。仅传目录可离线校验原始数据并重建汇总。

```sh
python -B -m miniprefix.benchmarks.dense_serving build-runner/dense-serving --worker build-runner/miniprefix/miniprefix_worker --model build-miniprefix-models/smollm2-135m-instruct/model.mpf
python -B -m miniprefix.benchmarks.dense_serving build-runner/dense-serving
python -B -m unittest discover -s miniprefix/tests -p "test_*.py"
```

原生 miniprefix_quantized_tests 另用小模型测试 128 请求竞争两槽、取消与超时、
部分分配失败、追加失败重试和异常清理。
