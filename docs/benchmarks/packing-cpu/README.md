# P9.8 Decode 权重预打包与局部性

以 [P9.7](../hybrid-cpu/README.md) 提交 74df3af 的行主序路径为基线。在构建计划时显式选择布局。原有调用默认使用 RowMajor。

```cpp
using namespace tinyinfer::cpu;
auto model = load_mpfx_decoder(path, 128, WeightLayout::Panel64);
auto ctx = model.plan.create_context();
ctx.set_thread_pool(std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid));
auto logits = ctx.prefill(ids);
```

## 数据路径

- 从原始张量按 stride 直接构造 FP32 [N/64, K, 64]，物理下标为 (col/64 × K + k) × 64 + col%64，整数除法。支持转置的共享词嵌入 LM Head。空矩阵及列数无法被 64 整除的矩阵使用行主序；不补零。调用方可用 layout() 查询实际布局。
- 每个 AVX2 GEMV 微内核连续读取一个 K×64 面板，将 64 个输出保留在八个向量累加器中，最后统一写回。保持原有 K 次序与 FMA 编译条件。单行 Q/K/V/O 也可走此路径。优化减少的是跨行跳读和部分和读写，未压缩 FP32 权重。
- 通用 GEMM、融合后处理和多行 prefill 共用同一份物理存储。通用列块在面板边界拆分，AVX2 微内核单独传入权重及输出行跨度。无 AVX2 时使用通用 packed GEMM。计划持有权重，多个上下文共享，decode 不再打包。
- DecoderPlan::packed_weight_bytes() 统计 Q/K/V/O、FFN 及 LM Head 的权重有效载荷，排除嵌入、归一化参数、分配器开销、KV 和激活工作区。SmolLM2 两种布局均为 537,919,488 字节（513 MiB）。基准进程为交替对照同时保留两个计划，正常单计划使用只保留一种布局。

## 测量方法

Windows i9-13980HX，MSVC Release、AVX2。SmolLM2-135M-Instruct FP32，容量 40。每个进程先加载两种计划，第二个进程反转加载和执行顺序。单线程与不绑核 Hybrid 16 线程分别预热一轮，再交替执行六轮。每轮重置上下文，prefill 32 个 token，强制输入 8 个固定 token。每次返回的完整词表均与行主序无池串行参考逐字节比较，检查 prefill 末行和每个 decode 位置。最终 48 条计时记录合计 432 对输出、21,233,664 个 logits 一致。

每轮 decode、注意力投影、FFN 投影和 LM Head 为 8 步的平均值。各耗时和带宽取 12 轮中位数。加速取同进程同轮旧耗时 / 新耗时的中位数。有效 GB/s 按每步投影权重字节数除以 Q/K/V/O、FFN、LM Head 投影总秒数再除以 10⁹ 计算，包含调度与计算，不能用于推断物理 DRAM 流量或缓存命中率。加载和结果比较不计入前向时间。

## 最终结果

| 线程 | 布局 | prefill ms | decode ms/步 | Q/K/V/O ms | FFN ms | Head ms | 有效 GB/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | row | 181.772 | 41.974 | 9.990 | 21.745 | 7.711 | 13.493 |
| 1 | panel64 | 172.328 | 31.091 | 5.813 | 17.420 | 5.894 | 18.540 |
| 16 | row | 100.676 | 38.567 | 10.493 | 21.038 | 4.260 | 15.090 |
| 16 | panel64 | 96.587 | 31.587 | 7.465 | 17.327 | 4.135 | 18.686 |

| 线程 | prefill 配对加速 | decode 配对加速 | Q/K/V/O | FFN | Head | decode 提速轮次 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.982× | 1.367× | 1.774× | 1.317× | 1.328× | 12/12 |
| 16 | 1.046× | 1.222× | 1.407× | 1.230× | 1.039× | 12/12 |

单线程 decode 改善最大的是 Q/K/V/O，其中也包含单行 GEMM 改走专用 GEMV 的收益。16 线程 FFN 投影中位耗时减少约 3.71 ms。16 线程有效带宽提高约 24%。单线程 prefill 仅 5/12 轮改善，配对中位数略慢。两种布局分别取中位数所得的比值与配对加速不同。

forward.csv、reverse.csv 是初版 16 列任务的探索数据。其 16 线程 decode 配对加速 1.376×，prefill 仅 0.907×。最终对至少 1024 列的 Panel64 多行投影采用 32 列任务，减少同一面板的跨线程拆分。paired1.csv、paired2.csv 为最终版。两批系统负载差异明显，无法仅凭跨批对比将全部变化归因于任务宽度。

## 构建成本

packing.csv 使用已加载的真实 MPFX 权重，排除文件读取、图构造和销毁。每种布局预热一次，轮换先后顺序测六轮，包含分配与权重复制。总耗时为同轮各项之和的中位数。

| 布局 | 转置 Head ms | 各层投影 ms | 总打包 ms |
|---|---:|---:|---:|
| RowMajor | 171.26 | 154.23 | 326.49 |
| Panel64 | 50.38 | 157.74 | 205.51 |

在该共享嵌入模型上，64 列分块缩小了转置读取的活跃数据范围。总打包耗时下降约 37%，各层投影打包略慢。完整加载含文件读取、校验、建图和打包，两个进程分别为 RowMajor 2162、2010 ms 和 Panel64 1477、1738 ms。每进程每布局只加载一次，CSV 中重复列出的 load_ms 为同一读数。

## 复现

沿用 P9.7 构建目录，变更 PackedMatMulRhs 结构后需重编所有相关目标。

```powershell
cmake --build build-decode-native --clean-first --target tinyinfer_packing_bench
$dir='build-decode-native/p98'
New-Item -ItemType Directory -Force $dir | Out-Null
$exe='./build-decode-native/benchmarks/tinyinfer_packing_bench.exe'
$model='build-miniprefix-models/smollm2-135m-instruct/model.mpf'
& $exe $model | Set-Content -Encoding ascii "$dir/paired1.csv"
if ($LASTEXITCODE) {exit 1}
& $exe $model --reverse | Set-Content -Encoding ascii "$dir/paired2.csv"
if ($LASTEXITCODE) {exit 1}
& $exe $model --pack-only | Set-Content -Encoding ascii "$dir/packing.csv"
if ($LASTEXITCODE) {exit 1}
```
