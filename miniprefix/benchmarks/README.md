# 性能与前缀复用实验

原生基准、压力测试和性能分析程序默认不构建。已有 MiniPrefix 构建目录可按下列命令开启并编译指定目标。

```sh
cmake -S . -B build-miniprefix -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-miniprefix --target miniprefix_stress miniprefix_prefix_index_bench
```

`miniprefix_attention_bench` 还需要 `TINYINFER_ENABLE_CUDA=ON`。
`miniprefix_launch_trace` 另需设置 `MINIPREFIX_CUPTI_ROOT`。关闭基准时不会查找 CUPTI。
Python 对照脚本若只调用 Worker，可单独构建 Worker。

CPU W8A8 的跨版本比较使用 `prefill_acceptance.py` 交替运行两个构建。
`cpu_sustained.py --track-prefill` 记录纯 Prefill、混合批次和回退次数，两个 Worker 都需要支持 PREFILL_STATS。
见 [P11.7 复现命令与结果](../../docs/benchmarks/cpu-prefill-acceptance/README.md)。
对相同缓存工作量的配对实验，加 `--verify-cache` 检查两版命中、淘汰、发布和 COW 计数。
`packed_prefill_fraction` 为实际计算的提示 Token 中进入纯 Prefill 或混合批次的比例。
见 [P11.8.1 复现命令与结果](../../docs/benchmarks/cpu-prefix-batching/README.md)。

`python -m miniprefix.benchmarks.mixed_budget` 比较固定和动态预算，见 [P11.8.2 混合长度负载](../../docs/benchmarks/cpu-dynamic-budget/README.md)。
加 `--joint` 比较相同基础目标下的动态和联合策略，见 [P11.8.3 延迟与公平性](../../docs/benchmarks/cpu-joint-latency/README.md)。
加 `--policies` 在同一版本上轮换固定、动态、联合、自动四种策略。建议使用 4 的倍数作为轮数。
见 [P11.8.4 完整验收](../../docs/benchmarks/cpu-scheduling-acceptance/README.md)。

状态：baseline.py 已建立 SmolLM2-135M-Instruct FP32 原生 CPU/CUDA 首个端到端基线，
见 docs/baseline.md 的测量协议与 docs/acceptance/baseline-smollm2-fp32.md 的冻结结果。
prefix_benefit.py 提供真实模型八请求负载的 off/cold/warm 独立进程 ablation，覆盖
共享 96-token 根、半数共享和零共享控制；协议见 ../docs/prefix_benefit.md。

保留 cold start 与 warm serving 两种窗口。记录模型/权重/tokenizer revision、精度、
硬件/驱动、构建、warmup、到达过程、输入/输出长度、原始时间戳与重复进程次数。

首批工作负载：无共享、共享系统提示、不同共享比例、多轮对话、分叉前缀、混合长度、
容量压力/抢占；同负载比较缓存关闭/开启，逐请求输出校验后再讨论性能。
报告 TTFT、TPOT/ITL、吞吐、排队、重算、实际跳过 token、缓存索引开销、显存/传输。

原始输出放仓库根目录 benchmark-results/miniprefix/（已被根 .gitignore 忽略），
经审阅的摘要与验证元数据再放文档目录。模拟轨迹、旧混合后端和新 GPU 常驻模型的数据分开。

`stress.cpp` / `stress.py` 提供同一 Engine 的长期混合压力测试及原生调用级耗时归因，
包含 watchdog、终态/输出/容量/回收检查及 Windows 进程内存采样。
协议和口径见 [长期压力测试](../docs/long_running_stress.md)。

`partial_prefix.py` 是当前非整页缓存的 off/cold/hot 配对测量入口：
正式延迟测量关闭耗时插桩，独立 profiling 轮次收集主机索引成本与 CUDA event COW 时间，
输出可复核 JSON 和 Markdown。详见 [成本观测与测量协议](../docs/partial_prefix_costs.md)。

`sustained.py` 用预定时间表向同一 worker 持续提交请求。`--summarize` 从原始 token 时间戳汇总延迟与吞吐，`--profile` 单独启用 CUDA forward 和主机准入/计划计时。负载配置、复现命令及实测见[持续到达基线](../docs/acceptance/sustained-arrivals.md)。

`capacity.cpp` / `capacity.py` 支持同一原生二进制比较共享准入与 Full/Adaptive 批量空间策略，
包含混合输入/输出长度、可调公共前缀和页池。主测量关闭成本计时，`--profile` 单独收集诊断，
协议见[批量工作页与缓存保留](../docs/batch_cache_balance.md)，结果见[验收](../docs/acceptance/batch-cache-balance.md)。

`attention.cu` / `attention.py` 比较原 256-thread 分页 attention 与 warp 版本，覆盖 144 个维度/上下文/批次形状，
用原 FP32 kernel 和独立 FP64 softmax 校验，并在独立进程内交错计时。CUDA event 统计的是 stream 时间，短 kernel 可能包含提交间隙。
`miniprefix_attention_bench --check` 只验证正确性，`--quick` 用于 sanitizer 边界子集。实现和验收见[warp attention](../docs/acceptance/warp-attention.md)。
