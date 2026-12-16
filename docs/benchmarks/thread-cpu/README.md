# P9.5 CPU 线程池与投影扩展性

基于 [P9.4](../short-prefill/README.md) 提交 3e3f4dd。默认单线程，不创建后台线程。调用方可在同步调用之间设置共享线程池。

```cpp
auto pool = std::make_shared<tinyinfer::cpu::ThreadPool>(4);
auto ctx = plan.create_context();
ctx.set_thread_pool(pool);
auto logits = ctx.prefill(ids);
ctx.set_thread_pool(nullptr);  // 恢复单线程
```

线程数含调用方。固定 N−1 个工作线程，条件变量等待，任务同步完成。共享同一池的外部提交串行执行，池内嵌套提交在当前线程执行，避免递归等待。任务抛错时先等待其余工作结束，再向调用方传播异常。各解码上下文仍需单独管理 KV 和 Workspace，同一上下文只支持同步调用。

通用 packed GEMM 按原列块划分，AVX2 GEMV 和 prefill GEMM 按 16 列的整数倍划分，末尾余数归最后一段。每个输出的 K 次序不变。低于 512 KiB 的权重和单列块走单线程，此阈值为减少唤醒的启发式选择。SmolLM2 的 192 列 K/V 仍串行。未并行化注意力、归一化等操作。

## 复现与口径

i9-13980HX，Windows、MSVC Release、AVX2，未绑核。每个进程以无池上下文生成参考值，按线程数升序或降序扫描，线程池与上下文构造均在计时外。每档预热一次，记录三轮。表中每列为两进程合计六轮的中位数。以首次达到各指标最高实测吞吐 95% 的采样档作为饱和参考点。延迟指标用中位耗时的倒数衡量吞吐。

- LM Head 为合成 FP32 [1,576] × [576,49152]，每轮连续调用三次取平均，权重 108 MiB。有效 GB/s = 权重字节数 / 单次秒数 / 10⁹，包含调度和计算成本，不能直接代表 DRAM 总线带宽。
- Up 为合成 FP32 [32,576] × [576,1536]，每轮复用同一份权重八次，按 2MNK 计算 GFLOP/s。该项反映热权重计算能力。
- SmolLM2-135M-Instruct FP32 每轮重置上下文，测 32 token prefill 及强制输入的四步 decode 均值。完整词表比较在计时外。每轮校验末次合成投影、prefill 末行及每步 decode。记录的 270 对模型输出共 13,271,040 个 logits 逐字节相同。

```powershell
cmake --build build-decode-native --target tinyinfer_thread_bench
$dir='build-decode-native/p95'
New-Item -ItemType Directory -Force $dir | Out-Null
$exe='./build-decode-native/benchmarks/tinyinfer_thread_bench.exe'
$model='build-miniprefix-models/smollm2-135m-instruct/model.mpf'
& $exe $model | Set-Content -Encoding ascii "$dir/ascending.csv"
if ($LASTEXITCODE) {exit 1}
& $exe $model --reverse | Set-Content -Encoding ascii "$dir/descending.csv"
if ($LASTEXITCODE) {exit 1}
```

## 结果

| 线程 | Head ms | 有效 GB/s | Up ms | Up GFLOP/s | prefill ms | decode ms/步 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.284 | 4.004 | 6.279 | 9.047 | 1108.245 | 142.188 |
| 2 | 15.62 | 7.251 | 3.24 | 17.586 | 634 | 113.019 |
| 4 | 9.733 | 11.635 | 1.998 | 28.352 | 476.732 | 99.988 |
| 6 | 7.556 | 14.988 | 1.468 | 38.56 | 426.378 | 101.461 |
| 8 | 6.033 | 18.772 | 1.177 | 48.125 | 417.76 | 105.587 |
| 12 | 5.811 | 19.503 | 1.249 | 45.351 | 414.422 | 107.538 |
| 16 | 5.97 | 18.971 | 1.169 | 48.442 | 395.052 | 113.219 |
| 24 | 6.681 | 16.975 | 1.385 | 40.888 | 410.702 | 116.742 |
| 32 | 5.722 | 19.794 | 1.143 | 49.577 | 406.101 | 118.374 |

## 选档与限制

| 指标 | 首次达到峰值 95% | 最优实测档 | 相对 1 线程 |
|---|---:|---:|---:|
| LM Head 有效带宽 | 12 | 32 | 4.94× |
| Up 热权重 GFLOP/s | 8 | 32 | 5.48× |
| 32 token prefill 吞吐 | 12 | 16 | 2.81× |
| 逐步 decode 吞吐 | 4 | 4 | 1.42× |

本机可先用 4 线程做逐 token 生成，12–16 线程做较长 prefill。8 线程的 Head 有效带宽已经达到峰值的 94.8%，12 线程达到 98.5%。24 线程出现回落，32 线程的峰值只比 12 线程高约 1.5%。整模型 decode 在 32 线程时比 4 线程慢约 18%，单个大投影的吞吐无法直接预测整模型延迟。大量小投影的唤醒与同步、串行算子、混合核心调度均可能影响结果，本轮未用硬件计数器分离影响。

升序扫描的 Head 峰值在 8 线程，降序在 32 线程。单线程 prefill 中位数分别为 917 和 1230 ms。未固定频率、核类型或系统负载，两次扫描的差异说明上述档位只适合作为本机调参起点。未启用自动选档，未测并发请求服务吞吐。
