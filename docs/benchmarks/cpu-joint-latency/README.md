# P11.8.3 首 Token 等待与生成延迟联合调度

[策略细节](../../../miniprefix/src/scheduler/README.md) · [各长度及总计](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-joint-latency/comparison.csv) · [各轮指标、计数、配置及文件散列](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-joint-latency/manifest.json)

## 使用方式

默认关闭。Worker 启动前可以在 PowerShell 中设置以下两个变量。

```powershell
$env:MINIPREFIX_DECODE_TARGET_US = "65000"
$env:MINIPREFIX_JOINT_LATENCY = "1"
```

对应 C++ 设置为 `config.decode_target_us=65000` 和 `config.joint_latency=true`。
仅关闭第二项恢复 P11.8.2 动态预算。两项均置零恢复固定预算。
目标是软约束。队列内的等待从 Engine 收到请求时开始，等待准入的请求仍按原有规则获取槽位和 KV 容量。
每步硬预算吃紧时的最小服务保障可能跳过部分 Decode，不保证客户端的最大 ITL。

## 测量

Windows i9-13980HX，MSVC Release，SmolLM2-135M-Instruct，W8A8 G64，
4 线程 blocking，亲和性掩码 0x55。基线为 933301a 的独立 Worker。
两边的基础目标都是 65 ms。Paged KV 每页 16 Token，共 256 页，最大并发 8，
上下文 160，每步最多 256 行，单请求 chunk 上限 96。共享组预热 17 Token，
每窗精确复用 510 Token，关闭组为 0。两边都检查清缓存后无活跃序列或 KV 页。

每窗 30 条请求，24、64、128 Token 各 10 条。用语料 Token 拼接公共前缀及首 Token 各异的后缀。
每个请求贪心生成 12 Token。带抖动的固定间隔开环到达。每轮打乱长度和速率顺序，
同一对使用相同到达时刻和提示，每轮交替基线和候选的执行先后。同一缓存模式保持进程及反馈状态。
最终测量 4 轮、48 个窗口，共 1440 个请求和 17280 个输出 Token，每个输出与原版 Dense 单请求参考核对。

TTFT 从计划到达计算，包括提交延迟。TPOT 为每请求首末输出跨度除以 11。
ITL 取实际相邻输出间隔。每组汇总 120 个请求、1320 个间隔，每种长度 40 个请求。
请求 Jain 对所有请求的 1000/TPOT 计算，接近 1 表示生成速度更均匀。
它不包括首 Token 等待，CSV 另列每类 TTFT、最大等待和按长度分组的平均速率 Jain。
P99 受少数慢请求影响，需结合逐轮数据解读。

饱和吞吐采用第 7 条完成后至第 22 条完成时的输出速率，避免最后不足一批的排空阶段。
每个高负载窗口都要求区间内至少 90% 时间有超过 8 条未完成请求。
每策略按 48 和 128 请求/s 的 8 个窗口取中位数，见 JSON 的 saturation_tok_s。
CSV 同时保留原有 20% 到 80% 完成区间速率和整窗吞吐，短窗口中前者会包含部分排空。
这是有积压时的输出速率，不能解读为可持续接入的请求数。

## 调参记录

[初版分组统计](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-joint-latency/pilot-comparison.csv) · [初版逐轮指标](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-joint-latency/pilot-manifest.json)

初版最多增加 35% 的时间预算，额外保障最多 7 行。共享缓存 128 请求/s 时 ITL P99 从 135 升至 188 ms，
四轮均回退。最终版将增幅限制为 10%，并按超时压力削减至零，额外保障最多 3 行。
两次实验使用相同的负载序列，但基线运行速度有变化。每次均与同轮基线比较，不把两次结果合并。

## 最终结果

固定的基础目标下，每个单元格为 P11.8.2 动态预算 → P11.8.3 联合调度。延迟单位 ms。
建议保留原有默认值，联合调度仅供显式试用。共享组 TTFT P99 改善，但没有同时改善生成尾延迟和公平性。

|缓存|请求/s|TTFT P50|TTFT P95|TTFT P99|TPOT P50|TPOT P95|TPOT P99|
|---|---:|---:|---:|---:|---:|---:|---:|
|关闭|6|111.5→104.2|314.4→352.0|637.3→545.5|22.1→23.0|46.3→42.0|63.3→54.8|
|关闭|48|1144.9→1246.7|2391.2→2910.7|2500.5→3302.2|50.1→49.0|63.7→69.8|65.5→72.6|
|关闭|128|1431.3→1866.1|2893.6→5380.1|2971.0→5441.8|50.5→51.0|60.7→68.2|63.0→78.9|
|共享|6|136.8→128.1|498.2→364.5|746.2→502.6|23.6→25.4|46.0→47.9|55.2→56.9|
|共享|48|1355.9→1375.5|2655.5→2748.9|3024.7→2840.0|48.0→48.5|63.3→63.1|65.2→71.2|
|共享|128|1597.5→1614.1|3075.5→3099.9|3431.9→3169.6|49.4→51.6|64.4→66.2|68.4→66.9|

|缓存|请求/s|ITL P50|ITL P95|ITL P99|请求 Jain|整窗 tok/s|
|---|---:|---:|---:|---:|---:|---:|
|关闭|6|17.9→18.6|62.5→61.7|79.7→74.3|0.867→0.859|70.0→69.0|
|关闭|48|51.9→52.3|76.6→82.3|88.8→95.3|0.901→0.861|112.3→112.9|
|关闭|128|53.4→49.6|78.2→88.4|87.9→122.9|0.913→0.917|109.7→87.8|
|共享|6|17.7→18.7|82.0→86.5|116.1→117.8|0.821→0.836|67.7→68.3|
|共享|48|42.8→41.9|101.7→112.6|137.5→147.4|0.880→0.850|106.1→103.5|
|共享|128|42.5→44.6|111.0→117.6|148.3→185.2|0.891→0.867|101.7→99.8|

|缓存|饱和吞吐基线 tok/s|联合调度 tok/s|相对变化|
|---|---:|---:|---:|
|关闭|126.935|115.148|−9.3%|
|共享|108.030|109.494|+1.4%|

- 关闭缓存、128 请求/s 下，四轮 TTFT P99 分别为 2689→3817、2957→2742、2687→5466、3064→3404 ms。
  第三轮饱和区间吞吐约 137→50 tok/s，拖累汇总尾延迟。未删除慢轮，也没有独立的频率或抢占测量可确定原因。
- 共享缓存、6 和 48 请求/s 的 TTFT P99 均有三轮降低。128 请求/s 虽然合并后 P99 下降，
  单轮 P99 仅一轮降低，ITL P99 四轮均升高。汇总改善不足以说明稳定收益。
- 共享缓存、128 请求/s 的短、中、长提示 TTFT 中位数分别为 1543→1417、1436→1419、1793→2177 ms。
  长提示中位数仍有回退。最小服务保障使请求能取得进展，无法保证完成时间。
- 在 65 ms 的基础目标下，等待 260 ms 后年龄权重已饱和。高负载时很多请求都能达到上限，
  此时年龄难以区分新旧请求。增加混合步的 Prefill 配额也会拉长已经在生成的请求的输出间隔。
  实验使用 256 行硬预算，硬预算仅有一行时的行为由独立回归覆盖。

## 复现与数值检查

从 933301a 和当前版本分别构建 Release 的 miniprefix_worker，当前版本另构建 miniprefix_quantized_compare。
在仓库根目录运行，`$base` 和 `$current` 分别指向两份 Worker。

```powershell
$env:MINIPREFIX_CPU_POLICY = "blocking"
python -m miniprefix.benchmarks.mixed_budget $base $current $model joint.gz --joint --requests 30 --repeats 4
& $compare $model docs/benchmarks/int4-objective/samples.txt joint
```

对照命令在一个请求已产生首 Token 后提交五个请求，分别覆盖关闭缓存和 17 Token 共享前缀，
捕获实际采样的 logits，与同平台独立 Dense、不分块参考逐字节比较。
两种调度的时间反馈会改变步号，按缓存模式、请求与输出位置对齐。

[Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-joint-latency/windows-logits.csv) 和 [Linux WSL](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-joint-latency/linux-logits.csv) 各 288 行，每行 49152 个 FP32 值，
均与各自平台的 Dense 参考完全一致。两种调度各 144 个输出位置均与对应平台 P11.8.2 记录相同。
原有 240 行 Prefill 二进制输出在每个平台内与 933301a 的 47185920 字节完全一致。
不保证跨平台逐位相同。两端各通过 64 项 CTest，Python 通过 64 项测试。
