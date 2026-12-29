# P10.6.7 · 分段校验、按需加载与权重预取

基于 [P10.6.6](../mapped-int4/README.md) 的 `5971e92`。本阶段保留原有读写接口，
新增 MPFQ0004 的显式导出和映射入口。测试模型为 SmolLM2-135M-Instruct，
使用 [G64 中预算计划](../int4-objective/mix_mid.plan)。作用范围为 TinyInfer CPU 解码器。

## 加载策略

| C++ 选项 | 命令行 | 返回计划之前 | 首次推理期间 |
|---|---|---|---|
| WeightLoading::Eager | --eager | 检查所有块，默认策略 | 复用验证结果 |
| WeightLoading::OnDemand | --demand | 校验元数据，构造只读视图 | 先验证，再访问 |
| WeightLoading::Prefetch | --prefetch | 同按需，额外预取最终归一化、输出头与全部层 | 同按需 |

三者都使用只读文件映射，直接引用同一个文件布局。主动预取在 Windows 使用
PrefetchVirtualMemory，在 Linux 以 256 个系统页为一批发送 madvise(MADV_WILLNEED)。
预取只发出操作系统提示，不承诺驻留，调用失败会报告错误。程序按需读取输入嵌入，
没有对整个嵌入表执行预取。预取调用时间计入加载。

MPFQ0004 保留 MPFQ0003 的 64 字节对齐与矩阵编码。输入嵌入每 32 行一个块，
最后一个块允许不足 32 行。其余每个 FP32 张量、整数代码区和缩放系数区各为一块。
末尾按存储顺序追加每块的 64 位 FNV-1a（含零填充），最后 8 字节为
头部（去掉魔数，含对齐填充）及校验表的 FNV-1a。此模型共 2,019 块，
文件 211,608,736 字节，比上一版多 16,152 字节。加载器根据已验证的维度、
精度掩码与文件长度推导偏移，检查元数据时无需扫描权重区。

首次取词嵌入前只检查对应的 32 行。每层在第一次计算前验证该层所有权重，
最终归一化和输出头在输出前验证。每块除校验和外还检查填充、数值范围和缩放系数。
同一计划的上下文通过 std::call_once 共享校验状态，异常不会标记为成功。
失败时不提交上下文长度，下一次尝试仍会检查失败块。未使用块的损坏可能直到访问时
才会被发现，要求启动前排除所有损坏时应选立即模式。校验和不能验证文件来源。
映射存活期间文件必须保持不变。

## 实测方法

- Windows MSVC Release 与 Ubuntu WSL2 GCC 11.4 Release，同机 i9-13980HX，
  主机 CPU 指令开启。每种系统及缓存状态下，按三种策略的六个排列轮换顺序，
  每种策略启动六个独立进程。每列独立取中位数，另记录总耗时最大值。
- 加载从打开模型到返回计划。首次推理包含创建上下文、16 线程池、
  首篇英文的 32 token Prefill 和贪心选取首 token。总耗时排除分词、
  进程启动和缓存准备。峰值为进程截至相应阶段的峰值工作集或峰值 RSS。
- Linux 在来宾本地临时文件系统使用单独副本，冷组逐轮驱逐该文件缓存，
  热组先完整顺序读取。mincore 确认冷组 0/51,663 页、热组 51,663/51,663 页驻留。
  该控制仅覆盖 WSL2 来宾缓存，宿主和物理设备仍可能有缓存。
  Windows 只做文件预读，未验证冷盘结果。
- Linux 缺页计数来自 getrusage，阶段缺页含主缺页和次缺页。
  Windows 的 PageFaultCount 未区分软硬缺页。请求预读的 I/O 不一定表现为进程主缺页。
  各组仅六轮，最大值不作 P99 估计。
- [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/prefetch-int4/linux/logits.csv) 和 [Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/prefetch-int4/windows/logits.csv) 分别对照上一阶段
  同计划 MPFQ0003 的复制加载。15 篇文本各自重置，比较 Prefill 末位及后续
  64 步原文 Decode 的全部 49,152 个 FP32 logits。每策略每平台 975 个位置。

## 结果

[Linux 汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/prefetch-int4/linux/summary.csv) 与 [Windows 汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/prefetch-int4/windows/summary.csv)。
三种策略在两个平台共 5,850 个位置与各自的参考逐字节一致，首 token 均为 284。

| 缓存 | 策略 | 加载 ms | 首推 ms | 总计 ms | 加载峰值 MiB | 首 token 峰值 MiB | 加载缺页 | 首推缺页 | 全程主缺页 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linux 冷 | 立即 | 318.10 | 79.84 | 398.03 | 205.43 | 211.14 | 4885.5 | 1356 | 1622 |
| Linux 冷 | 按需 | 11.45 | 268.79 | 279.74 | 15.94 | 106.50 | 43 | 3705.5 | 833 |
| Linux 冷 | 预取 | 23.35 | 235.02 | 260.78 | 15.94 | 106.68 | 44 | 2958.5 | 80 |
| Linux 热 | 立即 | 315.35 | 85.36 | 406.73 | 205.07 | 211.06 | 3271 | 1357 | 5 |
| Linux 热 | 按需 | 10.92 | 255.91 | 266.42 | 16.87 | 106.42 | 43 | 2910.5 | 5 |
| Linux 热 | 预取 | 10.37 | 235.29 | 244.97 | 16.88 | 106.45 | 44.5 | 2909.5 | 5 |
| Windows 预读 | 立即 | 368.15 | 85.43 | 453.58 | 206.37 | 212.38 | 51845.5 | 1531 | — |
| Windows 预读 | 按需 | 0.42 | 272.72 | 273.14 | 4.56 | 106.35 | 93 | 26115.5 | — |
| Windows 预读 | 预取 | 9.94 | 260.70 | 270.64 | 4.60 | 106.35 | 131 | 26061.5 | — |

**按需适合缩短进程启动至首 token 的时间。** 它把稠密权重的校验移到首轮计算，
同时跳过了大部分尚未访问的 108 MiB 输入嵌入。三个环境中首 token 峰值约减半。
若服务已完成加载才接收请求，立即模式在本轮提供了更低的首次推理延迟。
长时间服务可能触及更多嵌入页，表中峰值不代表长期上限。

**主动预取在 Linux 冷组的收益最明确。** 相比按需，首次推理主缺页从 828 降到 75，
预取自身使加载增加约 12 ms，总耗时中位数减少约 19 ms。六轮中四轮更快，
最慢一轮从 386 ms 缩短到 310 ms。Linux 热组只有三轮更快，Windows 预读组
只有两轮更快。各组样本较小，频率和系统调度噪声明显，例如 Linux 立即模式热组
总耗时中位数略高于冷组。保留显式策略选择，暂不将预取设为默认。
[Linux 分轮记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/prefetch-int4/linux/startup.csv) 和 [Windows 分轮记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/prefetch-int4/windows/startup.csv)
可用于复查顺序、实际缺页和内存计数。

## 使用与复现

```cpp
using namespace tinyinfer::cpu;
auto model = map_segmented_mpfx("mix-mid-v4.mpfq", 256, WeightLoading::OnDemand);
auto ctx = model.plan.create_context();
auto logits = ctx.prefill({1, 123, 567});
```

从已配置 examples、tests 和 benchmarks 的 Release 构建中运行。导出路径须为新文件。
若尚无 MPFQ0003 参考文件，用同一源模型和计划通过 `--mapped-plan` 导出。

```powershell
$build='build-decode-native'
cmake --build $build --target tinyinfer_mpfx_quantize tinyinfer_mpfx_decode tinyinfer_checkpoint_bench tinyinfer_mpfx_decoder_tests
$src='build-miniprefix-models/smollm2-135m-instruct/model.mpf'
$plan='docs/benchmarks/int4-objective/mix_mid.plan'
$ref="$build/mix-mid-v3.mpfq"
$model="$build/mix-mid-v4.mpfq"
& "$build/examples/tinyinfer_mpfx_quantize.exe" $src $model --segmented-plan $plan
& "$build/examples/tinyinfer_mpfx_decode.exe" --prefetch $model 1 123 567
python -B benchmarks/int4_prefetch.py "$build/results" --bench "$build/benchmarks/tinyinfer_checkpoint_bench.exe" --reference $ref --model $model
```

```bash
python3 -B benchmarks/int4_prefetch.py build-linux-p1066/results --bench build-linux-p1066/benchmarks/tinyinfer_checkpoint_bench --reference build-decode-native/mix-mid-v3.mpfq --model build-decode-native/mix-mid-v4.mpfq
```

仅传入已有的 linux 或 windows 结果目录可离线重算汇总。
