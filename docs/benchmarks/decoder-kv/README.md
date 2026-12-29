# P11.4.1 · CPU Decoder KV 存储与一致性验收

## 接口与事务

[DecoderKvStorage](../../../include/tinyinfer/backend/cpu/decoder_kv.h) 属于 TinyInfer CPU 后端。
[DenseDecoderKv](../../../src/backend/cpu/decoder_kv.cpp) 独占每层两个 FP32 张量，
默认 `plan.create_context()` 继续分配完整 Dense KV。自定义实现通过
`plan.create_context_with_kv(std::move(storage), allocator, chunk_size)` 注入。
每个上下文接收一个空存储，布局必须匹配 `plan.kv_layout()` 的层数、容量和紧凑 KV 宽度。
注入时存储自行管理内存，传入的 allocator 负责上下文工作区和输出。默认路径两者共用分配器。

1. Context 校验模式、容量和 Token 后，调用一次 `begin_append(committed, count)`。
   启动失败由存储保证原状。启动成功后所有内部块和层共用一次事务。
2. 每层每块通过 `writable` 直接写入新 K/V，并原地旋转 K。
   每个查询通过 `prefix` 读取到当前位置为止的历史和暂存行，组内各头复用视图。
   Dense 实现没有复制历史，也没有在按头计算的循环中增加虚调用。
3. 最终 logits 通过有限值检查后，执行不抛异常的 commit 并发布 profile 和长度。
   异常路径自动 rollback，保留原长度与 profile，projected_rows 仍统计已计算行。
   Dense 重试先覆盖后读取，reset 清空逻辑历史并复用内存。

当前 prefix 返回单段 Tensor 视图，按只读约定使用。未来分页路径还需处理跨页写入、
分段读取与全局 softmax。此阶段未接入 MiniPrefix 的页表、共享前缀或 COW。

## 数值与回归

FP32、W8A32、W8A8、W4A8、混合 INT4/INT8 每种精度各 288 个位置，覆盖英文、
中文和 Python 各 96 Token。每个位置比较全部 49,152 个 logits。每个版本内的分块追加
与逐步解码逐字节一致，另通过每种精度 9 次追加后单步检查。两个版本的 CSV 和
283,115,520 字节的原始 logits 分别逐字节一致。二进制 SHA-256 为
`79042C6EEB460AF96D4E05DFCD2EF03873514F99C693C694A2F34355AFCA8AC9`。
比较针对同一精度，未评价不同精度间的量化误差。

Windows 全量 CTest 64/64，WSL Ubuntu 22.04 相关 CTest 6/6，
MiniPrefix Python 35/35，benchmarks Python 39/39。注入测试覆盖布局不匹配、
开始事务失败、后续块读取失败、输出分配失败、重试、reset 与历史长度同步。

## W8A8 Serving

[分组和合并结果](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/decoder-kv/serving.csv) · [逐对吞吐](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/decoder-kv/pairs.csv) · [早期 KV 先分配实验](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/decoder-kv/kv-first.csv)

每个版本每档 6 次突发，每次 8 请求，共 48 请求、576 输出 Token。
输出 ID 与 P11.3 历史记录完全一致，峰值 KV 仍为 4.22、8.44 和 16.88 MiB。
下表每格从同轮 P11.3 到 P11.4.1。延迟单位为 ms。

|槽位|输出 tok/s|总吞吐变化|逐对变化中位数|TTFT P50|TTFT P95|平均 TPOT|ITL P99|
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|51.11 → 48.89|−4.35%|+0.93%|827.50 → 872.32|1735.54 → 2405.56|12.98 → 13.85|27.82 → 35.18|
|2|51.20 → 53.65|+4.79%|−0.82%|784.62 → 733.24|1897.38 → 1577.76|25.69 → 24.14|40.74 → 48.67|
|4|54.07 → 49.84|−7.83%|−1.60%|532.27 → 616.84|1413.89 → 1578.66|54.48 → 60.04|118.87 → 129.79|

历史 P11.3 吞吐为 57.88、62.84、60.49 tok/s，同一旧版 Worker 本轮也低于历史值。
单槽旧版各次测量从 36.18 到 63.12 tok/s。四槽新版在两次配对中分别慢 19.76% 和
27.46%，单槽 TTFT P95 增加 38.61%。所有慢样本都保留在汇总中。
逐对中位数接近零仍不足以确认性能持平。两槽总体吞吐提高也不能证明接口带来加速。

早期版本先分配 KV，再分配工作区，同轮相对旧版的吞吐变化为 −4.48%、−1.65%、+0.09%。
最终版本恢复了工作区、KV、A8 的原分配顺序。两次实验的机器表现不同，
无法据此把波动归因于分配顺序或虚函数调用。后续应固定线程亲和性并在同一进程重复测量
稳态 Decode，分开记录模型执行和排队耗时。

## 复现

在 Windows MSVC Release native、i9-13980HX 上使用 SmolLM2-135M-Instruct。
旧版取自 `4b79af8`。保留旧版 Worker，再以相同配置全量重编译新版。
旧版仅对 int4_bench 应用本阶段的可选二进制导出改动，推理库保持 P11.3。
按 [P11.1](../cpu-append/README.md) 准备 append-input.txt。
下面的命令在两个版本分别执行并保留各自输出。每行 CSV 对应二进制中的一行原始 FP32 logits。

```powershell
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
./build-decode-native/benchmarks/tinyinfer_int4_bench.exe $model build-decode-native/append-input.txt verify-append docs/benchmarks/int4-objective/mix_mid.plan build-decode-native/logits.bin | Set-Content build-decode-native/positions.csv -Encoding ascii
if ($LASTEXITCODE) { throw "logits mismatch" }
Get-FileHash build-decode-native/logits.bin
```

Serving 沿用 [P11.3](../dense-serving/README.md) 的三轮轮换、固定长度和预热方式。
同槽位的新旧 Worker 顺序交替。第二组对调参数，使每种配置各先运行三次。
每次运行的 candidate 对应 --worker，reference 对应 --reference-worker。

```powershell
$new = "build-decode-native/miniprefix/miniprefix_worker.exe"
$old = "build-decode-native/p113-worker.exe"
python -B -m miniprefix.benchmarks.dense_serving build-decode-native/paired --model $model --worker $new --reference-worker $old
python -B -m miniprefix.benchmarks.dense_serving build-decode-native/paired2 --model $model --worker $old --reference-worker $new
```

合并时用 `summarize(runs_a, runs_b)` 传入同一版本两组 runs.json 的解析结果。
吞吐以输出总量除以总时间，分位数从合并样本计算。
