# P10.5.4 · Decode 线程唤醒与联合派发

基于 [P10.5.3](../decode-scaling/README.md) 的 `e26180c`。测试环境为
Windows、i9-13980HX、MSVC Release、AVX-VNNI。使用真实 SmolLM2-135M-Instruct
的 G128 INT8 Head、W8A8 K4 权重。16 线程 Hybrid 池，无手动绑核。

## 结果

四种配置均通过逐 token logits 的逐位比较。每列独立取中位数。派发统计来自单独的
8 步运行，最后一列为每轮平均派发延迟的中位数。

| 策略 | Decode ms/步 | token/s | CPU ms/步 | 快于基线 | 并行派发/步 | 最后工作线程进入 µs |
|---|---:|---:|---:|---:|---:|---:|
| 阻塞、逐项 | 13.094 | 76.37 | 52.368 | — | 151 | 28.447 |
| 仅 40 µs 自旋 | 10.365 | 96.47 | 68.848 | 12/12 | 151 | 12.279 |
| 仅联合派发 | 11.943 | 83.73 | 47.607 | 11/12 | 121 | 28.317 |
| 自旋与联合派发 | 10.040 | 99.60 | 68.359 | 12/12 | 121 | 16.061 |

延迟优先时，组合方案的中位吞吐提高 30.4%，每步 CPU 时间按中位数增加 30.5%。
按同轮配对再取中位数，速度为基线的 1.315 倍，CPU 时间为 1.261 倍。
CPU 预算有限时优先只开联合派发，中位吞吐提高 9.6%，CPU 时间降低 9.1%。
K/V 原本串行，合入 Q 后并行派发数不变。Up/Gate 每层减少一次并行派发，
30 层合计从 151 次降至 121 次。不同投影的耗时和线程组规模会改变自旋命中机会，
两个开关的收益无法简单相加。

### 空任务唤醒

下表为最后一个工作线程进入回调的中位时间，单位 µs。

| 线程 | 连续阻塞 | 连续自旋 | 空闲后阻塞 | 空闲后自旋 |
|---|---:|---:|---:|---:|
| 2 | 0.50 | 0.30 | 39.75 | 36.95 |
| 4 | 14.55 | 0.30 | 47.15 | 67.45 |
| 6 | 20.95 | 0.40 | 88.05 | 113.95 |
| 9 | 26.85 | 0.50 | 113.45 | 145.50 |
| 16 | 35.65 | 0.90 | 156.45 | 167.05 |

密集派发受益最大。空闲 2 ms 后工作线程已经休眠，多数组合唤醒反而更慢。
自旋组还采用每线程信号和原子完成计数，结果包含这些同步实现的差异。
40 µs 是本机试验值，测试期间不同进程的绝对速度有波动，建议只比较同轮数据。
原有默认策略保持不变。

## 使用方式

```cpp
using namespace tinyinfer::cpu;
auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound, 40);
ctx.set_thread_pool(pool);
ctx.set_decode_teams({6, 1, 1, 6, 9, 9, 9, 16});
ctx.enable_joint_decode();
```

- 最后一个构造参数是每次等待的自旋预算，单位为微秒。默认 0 沿用阻塞路径。
  工作线程完成任务后短暂轮询自己的信号，调用线程完成分片后短暂轮询剩余任务数。
  到期转入条件变量等待。未入组的工作线程不参与本次屏障。销毁线程池会中断自旋。
- 联合调度默认关闭，仅影响使用多线程池的 W8A8 Decode。Q/K/V 和 Up/Gate
  分别共享一次派发，按组内最大的有效线程数分配 64 列分块。各投影仍直接写入原缓冲区，
  保留分组量化和点积顺序。Prefill 仍逐项调度。自旋设置作用于整个线程池。
- 联合组计入 `DecodeProfile::joint_groups` 并沿用 `qkv_ns` 和 `up_gate_ns`。
  组内投影并发执行，单项 `projection_ns` 不再分摊这部分耗时。

## 测量方法

同一程序轮换四种配置，固定 P10.5.3 的候选线程数，基线为阻塞等待、逐项派发。
英文、中文、Python 三组固定文本，每组先预热全部配置，每项测四轮，轮换先后顺序。
每轮先 Prefill 32 token，再强制输入后续原文。计时不含加载、Prefill 和结果检查。
各轮逐位比较无池单线程 K4 的 Prefill 末位及后续每步完整 logits。每个位置 49,152
个 FP32 元素，64 步用例覆盖 195 个位置。比较只检验调度一致性。

- `decode.csv` 每轮 64 步，关闭线程派发计时。用 GetProcessTimes 对进程用户态和内核态
  CPU 时间求差，再除以 64。CPU 时间跨线程累计，受系统计时粒度影响。报告轮均值的
  中位数，吞吐按中位延迟取倒数，配对比值在相同文本和轮次内计算。
- `model-wake.csv` 另跑 8 步，记录从提交线程取得状态锁后到最后一个工作线程进入任务的时间。
  先按每轮所有多线程派发求平均，再取各轮中位数。包含任务发布、调度与唤醒，
  和其他线程的计算重叠，不能从 Decode 延迟中直接扣除。
- `wake.csv` 连续执行固定规模空任务或在派发前请求睡眠 2 ms。每种组合四轮交替顺序，
  每轮一次预热和 40 次测量。记录进入 parallel_for 到最后一个工作线程进入回调以及全队返回的时间。
  与 P10.5.3 轮换线程数的微基准口径不同。

## 复现

在仓库根目录的开发者 PowerShell 运行，使用独立输出目录保存新测量。

```powershell
cmake --build build-decode-native --target tinyinfer_decode_scaling
$d = 'build-decode-native/dispatch'
New-Item -ItemType Directory -Force $d
$exe = 'build-decode-native/benchmarks/tinyinfer_decode_scaling.exe'
$model = 'build-miniprefix-models/smollm2-135m-instruct/model-g128.mpfq'
$texts = 'docs/benchmarks/int8-quality/samples.txt'
& $exe dispatch | Set-Content "$d/wake.csv" -Encoding ascii
& $exe $model $texts dispatch 64 | Set-Content "$d/decode.csv" -Encoding ascii
& $exe $model $texts model-wake | Set-Content "$d/model-wake.csv" -Encoding ascii
python docs/benchmarks/decode-dispatch/analyze.py $d
```
