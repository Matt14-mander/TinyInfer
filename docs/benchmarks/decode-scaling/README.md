# P10.5.3 · SmolLM2 Decode 线程与内存测量

基于 P10.5.2 `5ad621c`，Windows、i9-13980HX、MSVC Release、AVX-VNNI，
SmolLM2-135M-Instruct 30 层，G128 INT8 Head，W8A8 K4，16 线程 Hybrid 池，无手动绑核。
两组使用同一二进制与同一份权重。保留 Hybrid 默认策略。手动配置只覆盖
W8A8 Decode，0 表示沿用原策略，实际线程数受池大小和 64 列分块数限制。

## 逐投影扫描

32 token Prefill 后强制输入 8 个原文 token。英文、中文、Python 各预热一轮，
再轮换顺序测三轮。每轮所有投影请求相同线程数，候选为 1、2、3、4、6、8、9、12、16。
表中取每项可用线程数内的最低中位耗时，每个点 9 个样本，单位为 ms/步，
按层累计，含派发，不含激活量化。不同投影会相互影响，逐列选优只生成候选。

| 投影 | 默认 | 候选 | 候选耗时 |
|---|---:|---:|---:|
| Q | 2 | 6 | 1.5280 |
| K | 1 | 1 | 0.6504 |
| V | 1 | 1 | 0.6472 |
| O | 2 | 6 | 1.6770 |
| Up | 4 | 9 | 2.4659 |
| Gate | 4 | 9 | 2.2576 |
| Down | 4 | 9 | 2.5173 |
| LM Head | 12 | 16 | 1.2837 |

## 关闭跟踪与分项计时后的配对复测

每个长度独立启动进程，每篇文本预热后交替先后顺序测 6 对，共 18 对。
延迟为各轮平均每步耗时的中位数与最近秩 P95，吞吐取中位延迟的倒数。
不含模型加载、Prefill 和输出检查。两个进程的运行条件可能波动，仅在同轮比较。

| 步数 | 默认 → 候选 ms/步 | P95 ms/步 | token/s | 配对加速中位数 | 候选胜出 |
|---|---|---|---|---:|---:|
| 8 | 20.084 → 17.428 | 22.370 → 19.053 | 49.79 → 57.38 | 1.156× | 17/18 |
| 64 | 15.033 → 14.514 | 19.984 → 15.767 | 66.52 → 68.90 | 1.044× | 14/18 |

每轮与无池单线程 K4 比较 Prefill 末位及每次 Decode 的全部 49,152 个 FP32 logits，
包括预热和扫描，均逐位一致。64 步覆盖 3 × 65 个位置。强制相同输入隔离调度影响，
未评估量化相对 FP32 的质量。复测使用扫描时的三篇文本，不能据此推广到其他模型或机器。

## 调度与访存

`wake.csv` 从进入 parallel_for 前计时，到最后一个非调用线程进入空任务以及全队返回。
每组 100 次，空闲组先请求睡眠 2 ms，实际休眠时长由系统决定。单位为 µs。
`bandwidth.csv` 每次顺序读 256 MiB 并校验总和，轮换线程数，9 次取中位数。

| 线程 | 连续派发最后进入 | 空闲后最后进入 | 顺序读 GB/s |
|---|---:|---:|---:|
| 2 | 19.80 | 50.35 | 7.74 |
| 4 | 24.60 | 69.45 | 10.45 |
| 9 | 46.25 | 104.55 | 16.31 |
| 16 | 67.65 | 142.55 | 22.04 |

16 线程空任务返回耗时中位数分别为 85.15 和 166.10 µs。单层 K/V 只需约
22 µs，增加线程容易耗尽并行收益。空任务的等待可与真实计算重叠，不能直接累加到模型耗时。
顺序读从单线程 4.27 增至 16 线程 22.04 GB/s，尚未观察到明确平台。
`latency.csv` 的随机依赖读每 64 B 一个节点，32 KiB、512 KiB、256 MiB
分别为 2.82、12.88、195.05 ns，包含地址翻译等影响。

### LLC 硬件计数

独立 WPR 采集，英文 32+64，先默认后候选，各一次。按 QPC 窗口、线程池及调用者
TID 过滤，在同一逻辑处理器的相邻 CSwitch 上差分。依据 ETL 内计数器名称确定顺序。
只计完整运行片段，两组各跳过一个窗口内切出的不完整片段，窗口结束仍在运行的片段也不计。
无事件丢失。计数可能包含运行片段内的系统活动。

| 策略 | 运行片段 | 累计 CPU ms | LLC 引用 | LLC 未命中 | 未命中率 |
|---|---:|---:|---:|---:|---:|
| Hybrid | 38,014 | 2,536 | 171,738,906 | 144,566,195 | 84.18% |
| 候选 | 101,169 | 4,042 | 193,694,894 | 145,275,525 | 75.00% |

未命中率下降主要来自引用增多。每步未命中约 226 万与 227 万，CPU 时间增加约 59%，
应优先减少细粒度派发与同步。跟踪开销与切换次数相关，性能结论采用关闭 WPR 的配对实验。
本机 WPR 未暴露内存控制器读写事件。上述流式带宽是应用有效读速率。
按每步读取一次 139,057,152 B 打包权重计算，8 步候选对应 7.98 GB/s 有效权重吞吐。
两者均不能代表 Decode 实际 DRAM 总线带宽。LLC 未命中也无法区分缓存间传输、
预取和写回，仍需配有 IMC 计数器的环境才能判断内存通道是否饱和。

## 复现

在仓库根目录的开发者 PowerShell 中使用已配置的 Release 构建。输出放在独立目录，
避免覆盖基线。更换机器后先运行分析脚本，按 candidate 行调整复测参数。

```powershell
cmake --build build-decode-native --target tinyinfer_decode_scaling tinyinfer_llc_trace
$exe = 'build-decode-native/benchmarks/tinyinfer_decode_scaling.exe'
$model = 'build-miniprefix-models/smollm2-135m-instruct/model-g128.mpfq'
$texts = 'docs/benchmarks/int8-quality/samples.txt'
$out = 'build-decode-native/scaling'
New-Item -ItemType Directory -Force $out
foreach ($mode in 'wake','bandwidth','latency') {
    & $exe $mode | Set-Content -Encoding ascii "$out/$mode.csv"
}
& $exe $model $texts sweep | Set-Content -Encoding ascii "$out/sweep.csv"
python docs/benchmarks/decode-scaling/analyze.py $out
$teams = '6 1 1 6 9 9 9 16'
& $exe $model $texts $teams | Set-Content -Encoding ascii "$out/verify.csv"
& $exe $model $texts $teams 64 | Set-Content -Encoding ascii "$out/long.csv"
python docs/benchmarks/decode-scaling/analyze.py $out
```

Windows 上可另行采集硬件计数。WPR 需要管理员权限，ETL 含全机调度信息，仅保留在本地。
probe 固定使用上表候选。跟踪和窗口文件必须来自同一次运行。

```powershell
wpr -start 'benchmarks\decode_llc.wprp!DecodeLLC' -filemode -instancename TinyInfer1053
if ($LASTEXITCODE) { throw 'WPR start failed' }
try {
    & $exe $model $texts probe | Set-Content -Encoding ascii "$out/windows.txt"
} finally {
    wpr -stop "$out/llc.etl" -instancename TinyInfer1053
}
& build-decode-native/benchmarks/tinyinfer_llc_trace.exe "$out/llc.etl" "$out/windows.txt" |
    Set-Content -Encoding ascii "$out/llc.csv"
```
