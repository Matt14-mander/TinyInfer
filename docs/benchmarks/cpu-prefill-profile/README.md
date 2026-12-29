# P11.7.2 · SmolLM2 批量 Prefill 性能基线

## 测量设计

Windows，i9-13980HX，MSVC Release，进程掩码 0x55，四线程固定阻塞。
SmolLM2-135M-Instruct，G64 W8A8，预交错权重，模型 SHA-256
`fe826f487690854ac806197b60edffc2c76c6c446eede6b188e47763deae7aef`。
输入来自 [15 段文本](../int4-objective/samples.txt)，长提示顺次拼接，第 16 行从语料偏移 64 开始。
每次生成 5 个 Token，首 Token 后继续 4 步，忽略 EOS。两组使用相同模型、线程池和
ProjectionScheduler。逐请求和批量的先后顺序逐轮交换。B=1 两组都走逐请求路径，用于观察噪声。

**计时边界** 为同步 Runner。所有请求同时就绪，历史已准备，模型已常驻。
计时从第一次追加开始，包括本轮的 Tensor 工作区分配、KV 事务、投影、Attention、
logits 返回和贪心采样。逐请求组逐个交付首 Token，批量组在整批完成后统一交付。
每轮都新建 Runner，保留本轮 Prefill 工作区供 Decode 使用。后续两组均为批量 Decode
（B=1 除外），TPOT 从全组首 Token 就绪后计量。两组均不包含外层调度排队、协议传输、
前缀构建、查找或缓存发布。该口径反映计算路径，不能直接代表线上请求延迟。

- **历史**。Dense 为每个独立上下文预填相同历史。Paged 从缓存恢复物理页，页长 16，
  每次确认实际命中长度和 COW 计数。64 Token 的目标复用率 0%、50%、90% 分别复用
  0、32、57 Token，实际最高 89.06%。最后一组每请求复制 9 个有效尾页 Token。
- **时延**。每个配置先做一轮独立剖析（trial=-1），再做不带算子计时的配对测量。
  TTFT 分位数汇集请求，首个请求另算中位数。整批完成时间为最后一个请求 TTFT。
  TPOT 为每轮后续四步平均值，按轮取分位数。全部使用最近秩。四轮扫描的 P95/P99
  常等于样本最大值，仅适合筛查。下方独立长测用于复核一个代表性配置。
- **吞吐**。新增吞吐为实际追加 Token 数除以整批完成时间中位数。完整提示吞吐把
  跳过的历史计入分子。生成吞吐以全部输出 Token 除以 Prefill 与 Decode 总耗时，再取中位数。
- **资源**。记录进程内核与用户 CPU 时间之和，Windows 计时粒度较粗。使用同一计数分配器
  记录每次 Prefill 的 Tensor 基线、峰值和新增常驻量，含 KV 及上下文，排除不可变模型、
  STL 容器和测试保存的对照输出。该值是请求的 Tensor 字节数，不等于进程 RSS。
  上下文上限统一为 260，Paged 池按每请求 17 页和额外缓存页预留。
- **正确性**。每对逐行比较首 Token 及后续 4 步的完整 FP32 logits，每行 49,152 维。
  对照放在计时区间外。任何差异、批次回退、复用长度或 COW 计数不符、释放后有残留均中止。

## B=8 尾延迟复核

16 Token 等长提示，无历史。每种布局、每种模式各 100 轮，800 个请求。
[逐轮测量](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-profile/tail.csv)与[长测汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-profile/tail.summary.csv)独立于下面的四轮扫描。
每格依次为逐请求 / 批量。时间单位 ms，吞吐单位 Token/s。

| 指标 | Dense | Paged |
|---|---:|---:|
| 首个请求 TTFT 中位数 |39.76 / 242.80|32.73 / 204.85|
| 请求 TTFT P50 |170.97 / 242.75|149.62 / 204.48|
| 请求 TTFT P95 |317.35 / 310.86|276.38 / 257.42|
| 请求 TTFT P99 |359.62 / 325.45|313.06 / 275.72|
| 整批完成中位数 |308.09 / 242.80|265.84 / 204.85|
| 整批完成 P95 |361.71 / 310.86|313.82 / 257.42|
| 整批完成 P99 |414.35 / 325.45|335.68 / 275.72|
| 新增 Prefill 吞吐 |415.46 / 527.19|481.49 / 624.85|
| 生成吞吐 |102.34 / 123.07|114.07 / 138.35|
| TPOT P50 |19.71 / 19.20|20.62 / 19.67|
| TPOT P95 |25.76 / 25.49|26.40 / 25.48|
| TPOT P99 |28.05 / 28.30|27.78 / 27.59|
| Prefill CPU 中位数 |476.56 / 343.75|437.50 / 312.50|
| Decode 每步 CPU 中位数 |39.06 / 37.11|39.06 / 39.06|
| Prefill Tensor 峰值 MiB |97.26 / 101.58|101.48 / 105.80|

批量执行在 Dense 96 轮、Paged 98 轮更早完成整批。Paged 的新增吞吐提升 29.8%，
Prefill CPU 时间减少 28.6%，请求 TTFT P99 降低 11.9%。代价是 TTFT P50 增加 36.7%，
尤其第一个请求需要等待全部 8 行完成。后续 Decode 路径相同，TPOT P99 仅相差约 1%。
按轮的 P99 由第二慢的一轮决定。批量内的 TTFT 同时交付，不能将 800 个请求视为
800 次独立运行。下一阶段要兼顾交互延迟时，应对照小批提前交付和整批执行。

## 分维度扫描

共 15 种输入形状 × 2 种 KV 布局，含等长和变长。采用控制变量的扫描。
[原始记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-profile/grid.csv)和[全部统计](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-profile/grid.summary.csv)含每请求时间、两种吞吐、
CPU 时间、内存及各阶段耗时。下面每格按逐请求 / 批量排列。

### 固定提示 16 Token，无历史

| B | Dense 完成 ms | Dense 加速比 | Paged 完成 ms | Paged 加速比 |
|---:|---:|---:|---:|---:|
|1|32.6 / 31.2|同路径|27.1 / 27.1|同路径|
|2|68.7 / 52.7|1.30×|51.4 / 51.6|1.00×|
|4|127.5 / 98.3|1.30×|113.1 / 92.5|1.22×|
|8|253.4 / 229.6|1.10×|242.0 / 174.0|1.39×|
|16|562.3 / 451.7|1.24×|486.0 / 397.4|1.22×|

### 固定 B=4，无历史

| 提示长度 | Dense 完成 ms | Dense 加速比 | Paged 完成 ms | Paged 加速比 |
|---:|---:|---:|---:|---:|
|16|127.5 / 98.3|1.30×|113.1 / 92.5|1.22×|
|32|261.4 / 227.5|1.15×|231.5 / 186.0|1.24×|
|64|541.7 / 500.2|1.08×|477.1 / 407.7|1.17×|
|128|1341.6 / 1273.5|1.05×|1175.9 / 973.4|1.21×|
|256|3845.4 / 3676.5|1.05×|3013.2 / 2711.6|1.11×|

### 固定 B=8，64 Token 提示与变长对照

变长组为 64、32、16、8 各两条，合计 240 Token。时延单位为 ms，吞吐单位为 Token/s。

| KV | 历史 | TTFT P50 | 新增吞吐 | 完整提示吞吐 | TPOT P50 | Prefill CPU |
|---|---:|---:|---:|---:|---:|---:|
|Dense|0|570 / 964|474 / 499|474 / 499|17.5 / 18.1|1516 / 1344|
|Dense|32|315 / 561|418 / 457|835 / 913|20.9 / 18.3|891 / 734|
|Dense|57|112 / 138|248 / 401|2265 / 3667|18.3 / 19.2|297 / 156|
|Dense|变长，0|329 / 450|470 / 530|470 / 530|18.2 / 17.9|789 / 617|
|Paged|0|520 / 815|534 / 613|534 / 613|18.0 / 21.0|1500 / 1125|
|Paged|32|256 / 457|488 / 558|976 / 1116|16.3 / 16.9|859 / 609|
|Paged|57|99 / 105|319 / 502|2915 / 4592|15.9 / 15.8|289 / 141|
|Paged|变长，0|270 / 370|525 / 639|525 / 639|20.4 / 17.7|859 / 516|

28 个 B>1 的配置中，26 个的整批耗时中位数下降。Paged B=2、长度 16 和 Dense B=4、
长度 64、已有 32 Token 的差异在 1% 以内且方向相反。四轮结果不支持据此制定固定阈值。
批量提高整组处理效率时，原本靠前的请求也可能等得更久。

## 瓶颈定位

下表来自独立的单轮剖析，单位 ms。投影合计包括 QKV、O、Gate/Up、Down 和 LM Head。
量化属于投影，Softmax 属于 Attention，两者均不重复求和。KV 列计入逐请求写入视图准备
或批量的按页切片与 K/V 散写。逐请求直接写入 KV 的计算已在 QKV 内。分阶段时间与四轮
中位数来自不同运行。CSV 的未归类时间还包括外围事务、采样和结果复制等。

| 布局、形状、历史 | 投影 | Attention | KV | 批量 RoPE | 批量激活 | Tensor 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
|Paged 8×16，0|232.7 / 100.1|69.3 / 42.7|0.6 / 1.0|13.1|23.8|101.5 / 105.8|
|Paged 8×64，0|490.7 / 308.7|280.8 / 285.4|1.2 / 3.8|49.9|90.8|101.5 / 114.8|
|Paged 8×64，57|108.4 / 53.0|56.0 / 50.3|0.3 / 0.8|5.7|9.4|104.3 / 106.9|
|Dense 4×256，0|778.9 / 549.5|2562.4 / 2467.6|1.3 / 5.2|85.2|156.2|48.7 / 73.4|
|Paged 4×256，0|1317.5 / 1102.5|1935.6 / 2077.9|4.0 / 13.1|123.8|296.6|50.8 / 75.5|

1. **长提示优先优化 Prefill Attention**。B=4、长度 256 时，Attention 占批量剖析总耗时的
   74.4%（Dense）和 56.6%（Paged）。当前仍按请求、可见前缀逐行计算。先尝试跨请求和
   查询头并行，保留每个头的归约顺序，随后再测查询分块。在此之前不宜仅扩大 GEMM 批次。
2. **短后缀主要受投影和批次固定成本影响**。Paged 8×64 命中 57 时，投影从 108.4 降至
   53.0 ms。COW 复制约 0.4 ms，不能解释主要耗时。相同配置的完整提示吞吐可达
   4592 Token/s，但实际新增吞吐只有 502 Token/s。
3. **限制每批 Token 数**。4×256 时批量路径额外保留约 24.8 MiB Tensor，8×16 约 4.5 MiB。
   下一步应联合比较分块大小、首请求延迟、整批耗时和工作区峰值。Dense 与 Paged 的
   Attention 实现及逐请求切片长度不同，二者差异不能全部归因于页表访问。

## 正确性与回归

Windows 两份基准分别对照 4,350 和 8,080 行 logits，合计 12,430 行（含独立剖析轮），
全部与同布局逐请求路径逐位一致。Windows CTest 64/64、WSL Ubuntu 22.04 核心 CTest 9/9、
Python 46/46。两平台还各自重跑了 [P11.7.1 验收](../cpu-ragged-prefill/README.md)，
每个平台 240 行均与逐请求 Dense 参考逐位一致，覆盖 7 和 16 Token 页。本文所有性能
数据来自 Windows，Linux 只作编译和正确性验收。

## 复现

在仓库根目录使用 Python 3.10+、已开启 TINYINFER_BUILD_BENCHMARKS 的构建目录及本地模型。
按机器调整亲和性掩码，顺序运行并避免并发编译。

```powershell
cmake --build build-decode-native --target miniprefix_prefill_bench miniprefix_quantized_compare
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_bench.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','4'],stdout=open('build-decode-native/p1172.csv','w')); pin(p,0x55);exit(p.wait())"
if ($LASTEXITCODE) { exit 1 }
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_prefill_bench.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','100','tail'],stdout=open('build-decode-native/tail72.csv','w')); pin(p,0x55);exit(p.wait())"
if ($LASTEXITCODE) { exit 1 }
python -m miniprefix.benchmarks.prefill_report build-decode-native/p1172.csv 4
python -m miniprefix.benchmarks.prefill_report build-decode-native/tail72.csv 100
build-decode-native/miniprefix/miniprefix_quantized_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt prefill
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
```
