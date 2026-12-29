# CUDA COW 合并复制对比（2026-11-04）

同机旧/新 worker 交替运行；四类负载、off/cold/hot。每组合 6 次无耗时插桩测量，另有 3 次 profiling。
表中时间为中位数；原始数据保留所有样本、min/max、输出与计数。单请求输出吞吐不代表并发饱和吞吐。
旧 worker 为 329b240，其哈希与上一轮已提交基线一致。

|负载|模式|旧/新 TTFT ms|旧/新 TPOT ms|旧/新 tok/s|旧/新复制 ms*|COW MiB|配对吞吐比中位数|
|---|---|---:|---:|---:|---:|---:|---:|
|identical-tail|off|22.092 / 29.885|10.499 / 12.478|83.53 / 69.19|0.000 / 0.000|0.000|1.064|
|identical-tail|cold|24.791 / 17.123|12.577 / 7.864|71.80 / 111.99|3.510 / 0.494|1.318|1.312|
|identical-tail|hot|10.672 / 8.186|9.500 / 10.823|104.50 / 94.97|0.657 / 0.052|0.615|1.100|
|multi-turn|off|31.781 / 36.811|10.330 / 10.322|77.01 / 72.90|0.000 / 0.000|0.000|1.021|
|multi-turn|cold|43.924 / 30.112|14.936 / 9.810|51.75 / 81.01|3.980 / 0.724|3.691|1.536|
|multi-turn|hot|13.626 / 10.696|14.955 / 11.022|73.94 / 91.47|6.925 / 0.454|3.955|1.491|
|in-page-branch|off|25.582 / 25.123|13.443 / 13.180|68.72 / 68.52|0.000 / 0.000|0.000|1.176|
|in-page-branch|cold|27.398 / 19.604|12.606 / 8.411|68.90 / 103.55|5.358 / 0.220|1.318|1.081|
|in-page-branch|hot|12.992 / 14.167|13.483 / 11.454|81.19 / 85.92|6.978 / 0.468|1.362|1.298|
|zero-sharing|off|26.310 / 18.456|11.765 / 10.063|74.04 / 90.33|0.000 / 0.000|0.000|1.154|
|zero-sharing|cold|20.699 / 19.394|10.049 / 8.586|88.72 / 100.72|4.410 / 0.360|1.318|0.992|
|zero-sharing|hot|21.434 / 17.500|9.514 / 9.102|91.59 / 97.23|4.901 / 0.961|1.318|1.173|

*复制时间来自独立 profiling（3 次），不是正式延迟的可直接减项。CUDA event 区间包含提交间隙。
配对吞吐比按每轮新/旧计算再取中位数，不等于表中吞吐中位数相除。

## 结论与限制

多轮 hot 每次 8 个 COW 页、3.955 MiB，正常复制字节和页数在全部旧/新样本中一致。30 层模型的 API 调用数按代码路径从 480 次降为 16 次（每页 60→2）；这不是 GPU 内部 kernel 数的测量。
该负载复制区间中位数 6.925→0.454 ms，约减少 93.4%。旧版三个值为 8.033/6.925/5.102 ms，新版为 0.483/0.369/0.454 ms，三个新值均低于三个旧值。
多轮 hot 的同轮配对 TTFT/TPOT 加速比中位数分别约 1.342×/1.515×，单请求吞吐比约 1.491×。该组 off 对照吞吐比约 1.021×。

其他 off 对照也出现约 1.064×、1.176×、1.154× 的吞吐比；这些路径没有 COW，因此不能把所有端到端差异解释成优化效果。零共享 cold 的配对吞吐比为 0.992×，没有可见提升。
正式测量最长请求约 355.8 ms，没有本任务上一轮测量中的秒级长尾。旧版页内分叉 cold 的一个 profiling 复制区间为 43.009 ms，新版对应组也有 1.371 ms 高点，全部保留。
运行环境是 Windows/WDDM，未锁频或证明排除全部系统活动；6 次正式测量与 3 次 profiling 不足以给出稳定 p99。最稳健的结论是复制阶段显著下降，端到端收益取决于负载且存在波动。

热缓存 prime 成本不计入，测量包含 submit/step IPC 与事件交付，不包含加载、分词、warmup、统计查询和清空缓存。

## 回归

- CPU 全量 56/56：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/merged-cow-cpu-tests.log)。CUDA 全量 65/65：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/merged-cow-cuda-tests.log)。
- 二维有效区/行尾哨兵、K/V 之间注入失败、同步后回滚、重试及释放，保留现有 CPU/CUDA 模型与容量测试。
- CUDA memcheck：应用完成，零错误、零泄漏：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/merged-cow-memcheck.log)。
- Python 指标与配对汇总测试 13/13：[日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/merged-cow-metrics-tests.log)。
- 独立 Transformers 对照通过：44 个多轮生成用例、196608 个 logits，覆盖 CPU/CUDA 及缓存开关：[JSON](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/merged-cow-generation-history.json)。

[原始对比 JSON](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/merged-cow-comparison.json) · [实现与复现命令](../merged_cuda_cow.md)
