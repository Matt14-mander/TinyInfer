# 多个 DecodeContext 共享 CPU 线程池

## 任务分配

多个调用线程可以共享已经完成权重打包的 `DecoderPlan` 和一个 `ThreadPool`。每个请求独占自己的 `DecodeContext`、KV 和临时工作区。同一个上下文仍须按 token 顺序调用。跨请求批量 GEMM 的实验见[批量 Decode](../cpu-batched-decode/README.md)。

- [线程池](../../../src/backend/cpu/thread_pool.cpp)保留 N−1 个常驻工作线程。调用线程参与计算，所有提交同时执行的顶层回调总数最多为 N。嵌套调用在当前线程内联。
- `parallel_for` 为每次调用分别保存任务、完成计数和异常。分配时持锁，执行用户回调时释放锁。范围完成后即可归还执行槽，同一任务的慢分片不会占住已完成的槽。
- 没有空位时，提交方按拿到的票号等待。有空位时，根据活跃提交数、排队数、工作量与 `max_threads` 划分连续区间。每次提交的实际参与数可能减少。回调应处理整个 `[begin, end)`，避免依赖固定数量的参与者做同步。
- 调用方等待自己的所有区间完成，再接收该次调用中的异常。池级性能统计应在所有任务结束后读取，采样按各次调用结束的顺序记录。

## 绑核与调度偏好

`CoreAffinity::Unbound` 仍为默认值。显式指定的线程数超过可用槽位时，构造函数抛出 `std::invalid_argument`。[放置策略实现](../../../src/backend/cpu/thread_affinity.cpp)在作用域退出或发生异常时恢复调用线程原有设置。

| 平台 | 策略 | 限制 |
| --- | --- | --- |
| Linux | 先读创建线程的 `sched_getaffinity`，再按 sysfs 的物理核拓扑去重，用 `sched_setaffinity` 绑定单个逻辑 CPU | 优先读取 Intel 混合架构 PMU 的两类 CPU 列表，其次使用 `cpu_capacity`。没有可区分的类别时，两种偏好共享同一列表。缺失 SMT 拓扑时保留所有允许的逻辑 CPU。 |
| macOS | 根据 `hw.physicalcpu` 与 `hw.perflevel0.physicalcpu` 枚举调度槽，性能偏好使用 `USER_INITIATED`，能效偏好使用 `UTILITY` | QoS 由系统解释，无法保证实际核编号或核类型。外部线程原 QoS 为 `UNSPECIFIED` 时保持原样，避免退出时无法恢复。 |
| Windows | 保留原有处理器组检查，在进程掩码中按 `EfficiencyClass` 选核 | 原实现要求单处理器组且能区分核心类别。 |

`PerformanceFirst` 先使用性能核位置，再使用其余位置。显式的 `CallerBinding` 可跨多次调用保持首槽偏好，并发调度时调用方可以临时借用别的空闲槽。

参考 [Linux CPU 拓扑](https://docs.kernel.org/admin-guide/cputopology.html)、[Apple silicon 调度建议](https://developer.apple.com/documentation/apple-silicon/tuning-your-code-s-performance-for-apple-silicon)和 [Apple pthread QoS 接口](https://github.com/apple-oss-distributions/libpthread/blob/main/include/pthread/qos.h)。

## SmolLM2-135M-Instruct 实测

本次用 Intel Core i9-13980HX、Windows、MSVC 19.43、Release 和 `TINYINFER_ENABLE_NATIVE_ARCH=ON`。从同一份 `HuggingFaceTB/SmolLM2-135M-Instruct`（revision `12fd25f77366`）加载 MPFX 权重，预打包为 W8A8 G64，启用联合投影和并行 Attention。所有请求共享同一个 4 线程池，固定策略、默认不绑核、自旋预算为 0。这里测量独立上下文的解码吞吐，不包含服务端排队、预填充和跨请求批量 GEMM。

| 并发上下文 | 原吞吐 (token/s) | 新吞吐 (token/s) | 吞吐变化 | 原单步 P95 (ms) | 新单步 P95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 72.14 | 69.34 | −3.9% | 15.29 | 16.17 |
| 2 | 78.26 | 95.70 | +22.3% | 28.74 | 25.42 |
| 4 | 78.79 | 164.99 | +109.4% | 60.26 | 31.37 |

四个上下文的总吞吐达到原来的 2.09 倍，单步 P95 下降 47.9%。单上下文吞吐本次下降 3.9%，P95 上升 5.8%。两次独立运行中，单上下文吞吐中位数分别为旧版 75.85、68.36 和新版 75.21、67.06 token/s。主机状态会影响结果，这组数据无法单独确定回退原因。

以 [`6617b8c`](https://github.com/Matt14-mander/TinyInfer/commit/6617b8c) 的库为基线，在修改线程池前后分别构建同一基准驱动。按旧、新、新、旧的顺序运行四次。每次在三个并发度各预热一轮，再轮换次序各测六轮。每格取同一版本同一并发度 12 轮的中位数，P95 列取每轮单步 P95 的中位数。所有计时轮均通过逐步 logits 检查。

### 复现方法

在已配置好 C++ 编译器的终端中运行，最后一个参数是自旋预算，单位为微秒。命令使用单配置 Ninja，并假设已经准备好 SmolLM2 的 MPFX 文件。

```sh
cmake -S . -B build-pool -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON -DTINYINFER_BUILD_TESTS=ON
cmake --build build-pool --target tinyinfer_shared_decode_bench tinyinfer_thread_pool_tests
ctest --test-dir build-pool -R '^tinyinfer_thread_pool_tests$' --output-on-failure --no-tests=error
./build-pool/benchmarks/tinyinfer_shared_decode_bench /path/to/model.mpf 4 6 16 0
```

[基准程序](../../../benchmarks/shared_decode.cpp)为每个请求准备不同的 32 个 prompt token。所有客户端完成预填充后同时放行，各自用固定输入解码 16 步。每轮总吞吐为所有客户端的解码 token 数除以从放行到最后一步完成的墙钟时间。每轮 P95 从全部单步 `decode()` 延时按最近秩计算。计时结束后，程序将每个客户端每一步的完整 logits 与该版本顺序执行的结果逐字节比较，出现差异就返回错误。

[并发回归测试](../../../tests/thread_pool_test.cpp)还覆盖两个团队同时执行、满池释放、跨提交异常隔离、线程数上限、嵌套调用、绑核恢复和共享模型输出一致性。Linux 可额外使用 `taskset -c` 限定本机允许的 CPU 子集后运行测试。
