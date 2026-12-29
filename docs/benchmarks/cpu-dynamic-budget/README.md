# P11.8.2 动态 Token 预算与 Decode 延迟保护

[调度规则与配置](../../../miniprefix/src/scheduler/README.md) · [全量分组数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-dynamic-budget/comparison.csv) · [每轮计数、配置和散列](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-dynamic-budget/manifest.json)

**建议保持固定预算为默认值。** 已有流式生成受到长提示打断时，可试用
`MINIPREFIX_DECODE_TARGET_US=65000`。本轮六组负载的相邻输出间隔 P99 都下降，
但 65 ms 是软目标，所有组的间隔 P99 仍超出目标。关闭缓存时，低、中到达率的首 Token 等待明显变长。

## 实验设计

Windows，i9-13980HX，MSVC Release，SmolLM2-135M-Instruct W8A8 G64，4 线程 blocking，掩码 0x55。
独立 Worker 对比 6a9a86a 固定策略和动态策略。Paged KV 每页 16 Token，共 256 页。
上下文 160，批上限 8，每步限 256 Token，单请求 chunk 上限 96。
每个窗口 48 个提示，24、64、128 Token 各 16 条，固定生成 12 Token。
用真实文本 Token 拼接公共前缀与不同后缀，第 18 个 Token 各不相同。
共享组预热 17 Token、缓存容量 128 页，每窗口复用 816 Token，关闭组复用 0。
每窗口结束清缓存并检查无存活序列或 KV 页。每种策略的 576 条请求、6912 个输出 Token 均与旧版 Dense 单请求参考一致。

以带抖动的固定间隔开环到达，每轮打乱长度和速率顺序，配对使用相同请求与到达时刻，
两轮交换先后。每个缓存模式下复用预热后的进程，成本估计跨窗口保留。
下表为固定 → 动态，单位 ms。每格合并两轮共 96 条请求，TTFT 从计划到达算起，
TPOT 为每请求首末输出跨度除以 11，ITL 直接统计全部相邻输出间隔。
请求 Jain 为每请求生成速率（1000 / TPOT）的公平指数，越接近 1 越均匀，未计入首 Token 等待。

|缓存|请求/s|TTFT P50|TTFT P95|TTFT P99|TPOT P50|TPOT P95|TPOT P99|ITL P99|请求 Jain|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|关|6|246→350|865→1589|1228→1901|64.6→42.7|128→68|140→70|350→85|.663→.747|
|关|48|2991→3881|6611→8521|6948→8781|73.4→60.0|119→70|136→77|434→88|.943→.941|
|关|128|2444→2472|5389→5117|5697→5367|49.7→47.9|82→68|90→70|319→90|.926→.903|
|共享|6|1393→240|2489→716|2821→835|102.9→43.0|169→62|221→66|629→134|.536→.875|
|共享|48|4257→2833|9010→5730|9224→5910|92.0→55.9|175→67|187→81|847→151|.783→.940|
|共享|128|6115→3693|13809→7764|14578→8478|111.6→59.6|223→70|246→74|835→143|.853→.906|

每秒 128 个请求时，短、中、长提示的 TTFT 中位数分别为关闭缓存 2474→2435、2003→2452、2467→2611 ms，
共享缓存 6194→3480、4451→3556、6138→3915 ms。关闭缓存长提示组的请求 Jain 从 .924 降到 .881。
CSV 另列按长度分组的最慢首 Token、端到端 P95/P99 和三类平均速率的 Jain。

## 饱和吞吐与限制

取完成时间排序后 20% 至 80% 区间的实际输出速率。最高两档（48、128 请求/s）
每轮必须至少 90% 时间有超过 8 条未完成请求，本次均为 100%。每策略四个窗口的中位数如下。

|缓存|固定 tok/s|动态 tok/s|变化|
|---|---:|---:|---:|
|关|85.77|100.30|+16.9%|
|共享|44.89|88.11|+96.3%|

这是有积压时的服务速率，包含停止到达后的排队消化。单轮差异较大，例如关闭缓存 128 请求/s 时
动态吞吐为 103.6 和 134.5 tok/s。关闭缓存 48 请求/s 时全窗口吞吐从 74.84 降到 69.70 tok/s。
两轮不足以确定稳定增益或线上 P99，不能把共享组的变化完全归因于缓存命中。
复用量两边相同，策略改变了每步的计算量、混合组批形状和请求完成顺序。
后续调参应一起约束首 Token 等待、生成间隔和整窗吞吐。

## 复现

从各自源码版本独立构建 Release 的 miniprefix_worker，当前版本另构建 miniprefix_quantized_compare。
从仓库根目录执行，参数依次为基线、当前程序、模型和输出路径。

```powershell
$env:MINIPREFIX_CPU_POLICY = "blocking"
python -m miniprefix.benchmarks.mixed_budget $base $current $model mixed82.gz
& $compare $model docs/benchmarks/int4-objective/samples.txt budget
```

保留本地压缩事件流。随附的 CSV 和 JSON 由同一次运行生成。
[Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-dynamic-budget/windows-logits.csv) 和 [Linux WSL](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-dynamic-budget/linux-logits.csv) 数值诊断在一个请求已开始生成后追加五个请求，
固定与动态、无缓存与共享各跑一遍。逐次将 Engine 采样所用整行 FP32 logits 与独立 Dense 不分块参考逐字节比较，
同时核验贪心 Token。步骤号受实时反馈影响，跨运行按请求与输出位置对齐。

每个平台各 288 行、每行 49152 个值，全部与本平台参考逐位相同。
同一平台固定和动态策略之间各 144 个输出位置均一致。额外跨系统比较时，
固定和动态各有 61/144 个生成位置的 Token 不同，包含首次分歧后历史不同的续写。
旧版 P11.8.1 的 240 行 Prefill 对照在两个系统间也有 18 行 argmax 不同，
而各平台内部新版与旧版的 47185920 字节均完全一致。跨系统差异的具体来源尚未隔离。
本阶段验收范围为同平台调度等价性。Windows 和 Linux WSL 各通过 64 项 CTest，
Python 通过 62 项测试。
