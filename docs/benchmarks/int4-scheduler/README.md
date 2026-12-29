# P10.7.2 · Decode 投影线程自动选择

基于 [P10.7.1 离线扫描](../int4-scaling/README.md) 67b17a0。CPU W4A8 / W8A8
单行 Decode 可显式启用。既有调用不需要校准，Prefill、浮点输出头和默认调度不变。

## 接入

```cpp
using namespace tinyinfer::cpu;
auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid,
                                        CoreAffinity::Unbound, 40, SpinPolicy::Adaptive);
auto scheduler = std::make_shared<ProjectionScheduler>(pool);
auto model = map_segmented_mpfx("mix-mid-v4.mpfq", 96, WeightLoading::AsyncFixed);
auto ctx = model.plan.create_context();
ctx.set_thread_pool(pool);
ctx.enable_joint_decode();
ctx.set_projection_scheduler(scheduler);
auto chosen = ctx.decode_teams();
ctx.set_decode_teams({0,0,0,1,0,0,0,0});  // 仅强制 O 用单线程
ctx.set_decode_teams({});                  // 恢复自动决策
```

- 启动时按池构建一次调度器，多个上下文可共享。绑定时必须使用同一池对象。
  上下文缓存独立和联合两组决策，切换联合模式只需重新合并手动设置。
  reset 保留缓存，切换池或传入 nullptr 解除绑定，手动设置保留。
- 手动数组顺序为 Query、Key、Value、O、Up、Gate、Down、Head。非零优先。
  联合组内任意非零值接管整组，未指定成员按 1 处理，实际由内核取各成员经
  分块数限制后的最大值。未绑定时零值沿用原有启发式。
- decode_teams() 返回解析后的请求数，内核继续按列分块和线程池容量限制实际线程数。
  该缓存适用于固定模型和线程池，运行时不会重新探测负载。需要重新校准时构建新调度器。

## 成本计算

1. 用合成 256×512、G64 的 INT4 GEMV 测单线程每字节耗时 c。构造和量化也计入校准总时间，
   校准不读取用户模型。对 2、4、8、16 个参与者分别测空任务从派发到完成的墙钟耗时。
   线程上限取池大小与 16 的较小值，非二次幂上限也会测量。单线程池跳过探测。
2. 每个规模测短间隔（调用者执行两次 GEMV）和长间隔（执行 GEMV 至至少 64 μs）。
   每组先预热一次，采 7 次取中位数，两组中位数的平均值是 D(t)。
   这包括唤醒和同步，与 P10.7.1 的最后工作线程进入延迟口径不同。
3. 对每个投影组，将打包字节数 B（含缩放系数）按层取平均，Head 单算。
   联合组汇总成员字节并取最大列块数。单线程估计为 Bc，候选 t 的估计为
   `Bc / sqrt(t) + D(t)`。按参与者递增检查，受输出 64 列分块数限制，
   每人至少 128 KiB，预测耗时低于当前选择的 90% 才升级。
4. 联合调度还会尝试维持一个共同的线程组。取四个层内投影组都支持的最大已测线程数，
   按短间隔成本重算。只有每个投影组每人至少 16 KiB，且每组估计均不超过其串行时间
   的 60%，才统一使用该规模。这样可以减少在相邻投影间切换参与者。
   LM Head 每 token 仅运行一次，不用这项优惠。实际线程是否仍在自旋由线程池控制。
   平方根、门槛及两个间隔等权为经验假设。合成矩阵的缓存命中和真实层可能差异显著，
   INT8 恢复层与 INT4 共用估计，没有对各层单独调优。

## 验收方法

i9-13980HX，Windows MSVC / Ubuntu WSL2 GCC 原生指令 Release，16 线程 Hybrid 池，
自适应自旋上限 40 μs，未绑核。使用同一 SmolLM2-135M-Instruct
[G64 中预算模型](../int4-objective/mix_mid.plan)。以下顺序均为 QKV、O、Gate/Up、Down、Head。

- 原配置为 6/6/9/9/16。离线配置冻结 P10.7.1 的 Linux 1/1/1/1/16 和 Windows 2/1/2/2/16，
  代表上次扫描的选择，随机器负载变化可能失去优势。自动调度只使用启动探测及矩阵元数据。
- 每平台两个进程，每进程使用同一份映射，按 [冻结语料](../int4-objective/samples.txt)
  第 8 至第 13 篇验证（sorting、sql、bakery、optics、manual、harvest）。每篇创建新池并校准一次，三种方案共享池，使用全部六种执行顺序。
  各方案 12 段，每段 32 token Prefill、64 步 teacher-forced Decode。
  单步计时含 logits 分配及保留，排除加载、校准、Prefill 和逐字节比较。
- 校准时间从构造调度器至返回，不含池创建。生成决策的时间单列。原配置与离线方案
  无需在线校准，离线扫描成本不摊入本次测试。amortized_tok_s 只对自动方案
  每 64 步额外计入一次校准和绑定成本，共享同一调度器可降低实际摊销。
- 每方案汇总 768 步，P95、P99 按排序第 730、761 项取值。每段的 Prefill 末尾
  及每步 49,152 维 FP32 logits 与相同模型、非联合、显式单线程的参考逐字节比较。
  调度方式相同也可能因时段和执行顺序产生差异。来宾核心未与宿主物理核心隔离。

## 探索性对照

初版只用两个间隔的等权成本。在第 2 至第 7 篇文本上，Linux 自动吞吐 94.77 token/s，
原配置 51.76，离线 99.71。Windows 自动 67.55，原配置 89.33，离线 67.18。
Windows 的 8 线程短、长间隔派发中位数约为 1.05 和 36.6 μs，Linux 为 67.82 和
81.77 μs。这促使我们测试连续投影使用相同线程组的条件。原始记录保存在
[Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/linux/equal-gap/summary.csv) 和 [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/windows/equal-gap/summary.csv)
的 equal-gap 目录。下方最终验收更换文本和测量时段，仅在各自同轮比较三种配置，
不能用前后两次绝对吞吐的差值估计单一规则的贡献。

## 结果

两轮合并的单步延迟单位为 ms。最后一列将启动校准及决策生成摊入每段 64 步，
不含 Prefill。每轮明细可在 [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/linux/summary.csv) 与 [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/windows/summary.csv)
汇总中查看。

| 平台 | 配置 | 中位 | P95 | P99 | token/s | 摊销后 token/s |
|---|---|---:|---:|---:|---:|---:|
| Linux | 原配置 | 17.635 | 22.056 | 25.682 | 55.776 | 55.776 |
| Linux | 离线 | 9.785 | 12.385 | 14.326 | 100.403 | 100.403 |
| Linux | 自动 | 9.701 | 12.914 | 15.663 | 99.047 | 97.907 |
| Windows | 原配置 | 8.664 | 11.341 | 12.724 | 113.901 | 113.901 |
| Windows | 离线 | 7.974 | 10.197 | 12.116 | 123.742 | 123.742 |
| Windows | 自动 | 9.055 | 11.974 | 14.274 | 107.846 | 107.118 |

| 平台 | 校准中位 ms | 校准最大 ms | 决策生成中位 μs | 8 线程短 / 长间隔中位 μs |
|---|---:|---:|---:|---:|
| [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/linux/calibration.csv) | 7.668 | 8.041 | 3.647 | 59.71 / 75.37 |
| [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/windows/calibration.csv) | 4.095 | 4.290 | 4.100 | 1.05 / 37.45 |

- Linux 12 段中自动方案全部快于原配置，6 段快于离线配置。6 次选 1/1/1/1/8，
  5 次选 1/1/1/1/16，1 次选 1/1/4/1/16。合并吞吐比原配置高 77.6%，
  比离线低 1.4%。P99 比原配置低 39.0%，比离线高 9.3%。
- Windows 12 次均选 8/8/8/8/16，仅 2 段快于原配置，1 段快于离线。
  合并吞吐比原配置低 5.3%，比离线低 12.8%，P99 比原配置高 12.2%。
  短间隔空任务成本低不能保证真实投影间工作线程仍处于活跃状态。
  O 和 Down 仅有 9 块，8 人分配不均，平方根模型也未估计最慢参与者的尾块代价。
  这些是待验证的解释。本轮保留可选接口，Windows 优先沿用离线方案，
  之后可用一次短序列真实投影探测校验共同线程组的选择。
- [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/linux/decode.csv) 和 [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-scheduler/windows/decode.csv) 的最终对照共 4,608 个
  Decode 位置及 72 个 Prefill 末尾均逐字节一致。验证范围为同平台同模型的调度等价性。
  以上是单台机器两轮测试，不能外推至不同 CPU 或原生 Linux。

## 复现

从 P10.7.1 的构建和模型出发，DecodeContext 布局有变化，调用方需一起重新编译。

```bash
cmake --build build-linux-p1066 --target tinyinfer_int4_scaling tinyinfer_incremental_decode_tests tinyinfer_mpfx_decoder_tests
python3 -B benchmarks/int4_scheduler.py build-linux-p1066/results72 \
  --bench build-linux-p1066/benchmarks/tinyinfer_int4_scaling --model build-decode-native/mix-mid-v4.mpfq
python3 -B benchmarks/int4_scheduler.py docs/benchmarks/int4-scheduler/linux
python3 -B -m unittest discover -s benchmarks -p 'test_int4*.py'
```

Windows 换为本机构建目录和 exe。只传结果目录会离线校验并生成 summary.csv。
