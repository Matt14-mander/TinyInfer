# P11.7.5 · CPU W8A8 批量 Prefill 验收

本文记录 P11.7.5 的历史行为。后续版本在无依赖时允许[跨越缓存恢复边界组批](../cpu-prefix-batching/README.md)。

[固定批次汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-acceptance/comparison.csv) · [持续到达汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-acceptance/serving.csv) · [运行清单](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefill-acceptance/manifest.json)

## 使用

在仓库根目录运行。准备 [SmolLM2-135M-Instruct MPFX 权重](../quantized-runner/README.md)。
Windows 在 VS 开发者终端使用 Ninja，Linux 去掉可执行文件的 .exe 后缀。

```powershell
cmake -S . -B build-final -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-final --target miniprefix_worker miniprefix_prefill_bench miniprefix_quantized_compare
```

下面的例子读取仓库内预分词的样本，同一 Worker 内同时提交四个请求。用不同 ID 重放相同提示时可以复用前缀。

```python
from pathlib import Path
from miniprefix.bindings.python.client import NativeEngine

texts = Path("docs/benchmarks/int4-objective/samples.txt").read_text().splitlines()
prompts = [list(map(int, s.split()[2:34])) for s in texts if s.startswith("text ")][:4]
with NativeEngine("build-final/miniprefix/miniprefix_worker.exe",
                  "build-miniprefix-models/smollm2-135m-instruct/model.mpf",
                  "cpu-w8a8-paged", context=96, batch_size=8, token_budget=256,
                  chunk_size=32, block_tokens=16, kv_blocks=128, prefix_cache_blocks=48) as e:
    for turn in range(2):
        for i, prompt in enumerate(prompts):
            e.submit(f"{turn}-{i}", prompt, 8, None)
        while e.pending:
            for event in e.step():
                print(event["request_id"], event["token_id"])
        print(e.prefill_batch_stats(), e.stats()["prefix_reused_tokens"])
```

将 prefix_cache_blocks 设为 0 可观察关闭缓存时的组批。缓存打开时，Engine 会在尚未恢复前缀的请求前结束当前组，
以便较早的请求先发布或淘汰缓存。一次提交多个请求不保证它们一定进入同一批。计数是进程内累计值，比较窗口时取差值。

## 执行与审查结论

- 直接调用 DecodeBatchWorkspace、Dense 和 Paged Runner 均以 `tinyinfer::cpu::default_prefill_policy` 为准。
  默认启用跨请求及 GQA 并行 Attention、非矩阵算子优化、Auto FFN 分块和 Joint 联合投影。
  Worker 默认 4 线程阻塞等待。MINIPREFIX_CPU_POLICY 控制等待与负载策略，和投影分块分开配置。
- Attention 需要稳定的 KV 视图。小任务、单线程和无法保证视图稳定的存储保留原有路径。
  G64 多线程 AVX-VNNI 预交错权重从 64 行开始尝试 Gate/Up R4、Down R5，SmolLM2 的 256 行 FFN 保留 4×32。
  [分块依据](../cpu-prefill-tiles/README.md)及[联合派发复测](../cpu-prefill-dispatch/README.md)。
  C++ 可显式选择 Separate 或 Balanced。历史对照关闭算子和 Attention 并行时不会误启用联合派发。
- 批次检查请求唯一性、计划、线程池、量化内核和上下文容量。先分配独立结果行，再准备物理页。
  Workspace 失败会逆序回滚已开始的追加，Runner 清理未接管的预约。成功后才提交上下文长度。
  Workspace 返回的 logits 在下一次调用时失效，Runner 已复制给各请求。单个 Runner 仍需串行调用。
- 原有 Engine 已支持混合 Prefill/Decode。P11.7 不改变请求顺序、抢占、Token 预算或前缀发布规则。
  LM Head 只投影每个请求的最后一行。数值检查覆盖这些可观察行和后续 Decode，不声称输出了提示内部每个位置。

## 与 P11.7.2 的固定批次对照

Windows i9-13980HX，MSVC Release，native AVX2/AVX-VNNI，进程掩码 0x55，4 线程 Fixed，
SmolLM2-135M-Instruct 在线打包 G64 W8A8。对照为独立构建的 68e909b，实验为 700c2e3 加本阶段默认策略整理。
两轮按旧、新、新、旧启动进程，每进程一轮独立剖析和两次计时。各版本先用相同输入核对批量与串行
Prefill 末行及后续四次 Decode 的全部 logits、KV 用量、COW 和释放。30 组配置覆盖两种 KV。
单请求是串行对照。多请求 28 组共 112 对 TTFT 全部下降。单组只计时四次，不据此报告 P99。

TTFT 从 Runner 开始追加至选出第一个 Token，不含模型加载、排队、前缀预填或查找。
Dense 先写入等长历史，不共享物理页。Paged 预先恢复前缀，追加时计入 COW。
50% 为 32/64，名义 90% 实为 57/64，后者每请求复制一个尾页。吞吐分子只含新增提示行。
TPOT 为后续四步 Decode 平均时间。表格展示中位数，降幅先逐次配对再取中位数。

| Paged B×长度 | 命中 | 旧 → 新 TTFT ms | 配对降幅 | 旧 → 新 新增 Token/s | 旧 → 新 TPOT ms |
|---|---:|---:|---:|---:|---:|
|2×16|0|52.29 → 25.55|50.25%|612 → 1252|13.24 → 11.93|
|8×16|0|172.58 → 86.68|51.20%|742 → 1477|18.19 → 18.68|
|16×16|0|358.40 → 187.16|49.10%|714 → 1368|24.65 → 30.10|
|4×128|0|988.36 → 444.94|56.63%|518 → 1151|21.86 → 19.84|
|4×256|0|2672.59 → 1091.99|60.05%|383 → 938|25.19 → 25.75|
|8×64|0|758.90 → 400.57|45.93%|675 → 1278|19.05 → 22.42|
|8×64|50%|396.19 → 200.21|51.17%|646 → 1279|15.69 → 21.02|
|8×64|89.06%|106.71 → 55.56|46.04%|525 → 1008|18.58 → 23.38|
|8×64/32/16/8 循环|0|346.92 → 175.17|49.30%|692 → 1370|18.57 → 23.88|

多请求配对降幅的组间中位数为 Dense 58.6%、Paged 49.1%。单请求同一路径只赢 2/4，说明环境存在波动。
每次分别用本进程串行整批时间归一化，再算新旧耗时比，降幅仍有 60.5% 和 54.0%。
进程 Prefill CPU 时间按各组中位数比较，分别降低 25.0% 和 7.7%。
Runner 分配器可见的张量峰值增加最多约 4 KiB，排除了模型、标准容器和外部结果，不能换算成 RSS。

**固定批次 TPOT 有回退**。Dense 和 Paged 各有 12/14 组中位数上升，组间中位增幅 14.8% 和 9.0%。
按运行轮次拆开，Paged 首轮降低 7.9%，反向轮次上升 32.7%。四步窗口对进程顺序和系统状态敏感。
本次没有证据将其归结到特定 Decode 内核，持续生成延迟需单独跟踪。

## 开环持续到达

相同到达时间、四条 32 Token 提示轮换，每请求生成 8 个 Token。最大批量 8，每步 256 Token，
分块 32，16 Token 页，128 个 KV 块，开启缓存时容量 48 页。每点两轮反转新旧顺序。
40 请求扫描 12/64/128 req/s，高负载另测 96 请求的 64/128 req/s。
每版 1,872 个请求，核对所有输出 ID、复用计数、回退及清空后的资源。低负载用默认策略整理前的 700c2e3，
高负载使用整理后的 Worker。各自与同一旧版同步对照，原始散列见清单。
时间从计划到达算起，包含控制器和排队。下表为旧 → 新，延迟单位 ms，吞吐为按完成时间去掉首尾各约 20% 的输出 Token/s。

| 请求数 / req/s | 缓存 | TTFT P50 | TTFT P95 | TTFT P99 | TPOT P50 | 吞吐 |
|---|---|---:|---:|---:|---:|---:|
|40 / 12|关闭|92 → 40|214 → 76|243 → 85|47.9 → 16.8|104 → 94|
|40 / 12|冷|30 → 35|70 → 95|99 → 135|14.9 → 16.6|95 → 98|
|40 / 12|热|25 → 23|63 → 38|97 → 50|11.8 → 11.6|95 → 97|
|96 / 64|关闭|1768 → 766|3385 → 1391|3527 → 1522|36.7 → 25.7|151 → 255|
|96 / 64|冷|452 → 585|734 → 1055|760 → 1167|19.3 → 21.5|357 → 320|
|96 / 64|热|336 → 286|692 → 592|738 → 613|22.3 → 21.4|343 → 360|
|96 / 128|关闭|2119 → 1213|4135 → 2185|4315 → 2372|32.0 → 19.0|153 → 260|
|96 / 128|冷|764 → 805|1443 → 1409|1557 → 1514|17.4 → 17.0|349 → 362|
|96 / 128|热|742 → 848|2055 → 1851|2287 → 2001|21.7 → 23.1|305 → 310|

只用 96 请求两档的积压时间占比 ≥90% 的点估计饱和吞吐，取两档中位数。
关闭缓存 151.9 → 257.2（+69.3%），冷缓存 353.0 → 341.0（−3.4%），热缓存 323.9 → 334.8（+3.4%）。
冷缓存从空缓存开始，平均每请求复用 29.71 个 Token，热缓存预填后复用 31 个。
高负载关闭缓存时，新版每轮混合批次中位数为 41 / 35，冷、热均为 0。
在这个工作负载中，开启缓存后的首次恢复屏障阻止了跨请求 Prefill。冷、热结果不能归为批量内核收益。
40 请求窗口不足以稳定达到饱和，尾分位样本也有限。后续优先研究有依赖的缓存发布与可安全并行的请求边界。

## 正确性与收尾范围

Windows 和 Ubuntu 22.04 WSL 分别完成 64 项 CTest。全量回归发现普通图与执行计划的连续四列
LayerNorm 在 Linux native 构建出现舍入差异。两条路径现在共用同一个内核，保留严格相等检查。
这项修复不涉及 SmolLM2 的 RMSNorm。性能测试使用修复前的 W8A8 路径，修复后重跑数值和回归。

Dense、7/16 Token 分页、17 Token 共享前缀、非均匀追加、混合批次及 Decode 共 240×49152 个 FP32 元素。
每个平台独立比较 68e909b 和最终版本，47,185,920 字节完全相同，且各自与逐请求执行一致。
Windows 与 Linux 之间存在旧版就有的数值差异，argmax 相同 222/240，RMSE 0.26837，最大绝对误差 1.61846。
没有跨平台逐位一致保证。P11.7 验收覆盖 CPU W8A8 批量 Prefill，不包含跨平台算术统一或调度顺序变更。

## 复现

在空的基线目录解压旧提交。只同步增加二进制输出的对照程序，保留旧 Worker、计时程序和推理代码。
下面使用当前源树重测两档负载。计时受宿主机影响，比较同轮结果。Linux 使用实际可用的核掩码。

```powershell
git archive -o build-final/base.tar 68e909b
New-Item -ItemType Directory build-base-src
tar -xf build-final/base.tar -C build-base-src
Copy-Item miniprefix/benchmarks/quantized_compare.cpp build-base-src/miniprefix/benchmarks/quantized_compare.cpp
cmake -S build-base-src -B build-base -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON
cmake --build build-base --target miniprefix_worker miniprefix_prefill_bench miniprefix_quantized_compare
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
$text = "docs/benchmarks/int4-objective/samples.txt"
python -m miniprefix.benchmarks.prefill_acceptance build-base/miniprefix/miniprefix_prefill_bench.exe build-final/miniprefix/miniprefix_prefill_bench.exe $model $text build-final/fixed
$env:MINIPREFIX_CPU_POLICY = "blocking"
python -m miniprefix.benchmarks.cpu_sustained build-final/miniprefix/miniprefix_worker.exe $model build-final/short.gz --reference build-base/miniprefix/miniprefix_worker.exe build-final/ref-short.gz --rates 12 64 128 --requests 40 --track-prefill
python -m miniprefix.benchmarks.cpu_sustained build-final/miniprefix/miniprefix_worker.exe $model build-final/load.gz --reference build-base/miniprefix/miniprefix_worker.exe build-final/ref-load.gz --rates 64 128 --requests 96 --track-prefill
./build-base/miniprefix/miniprefix_quantized_compare.exe $model $text prefill build-final/base.bin
./build-final/miniprefix/miniprefix_quantized_compare.exe $model $text prefill build-final/final.bin
python -c "from pathlib import Path; a,b=[Path('build-final/'+p+'.bin').read_bytes() for p in ('base','final')]; assert len(a)==47185920 and a==b"
cmake --build build-final
ctest --test-dir build-final --output-on-failure
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
```
