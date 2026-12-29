# P11.8.1 前缀缓存依赖与安全组批

[持续到达主测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/serving.csv) · [异种子复测](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/repeat-serving.csv) · [逐行 logits](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/staged.csv) · [主测配置及文件散列](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/manifest.json)

## 何时允许跨过一次缓存恢复

P11.7.5 在缓存开启时遇到尚未恢复的请求一律结束当前组。现在 Engine 仍按原 Scheduler 顺序、Token 预算和
chunk 大小处理。只有启用前缀缓存的量化分页 CPU Runner 实现了提前恢复协议。其他后端默认拒绝，原来的缓存关闭路径不调用该协议。

1. KVManager 无副作用地预览候选请求的最长前缀，至少留一个 Token 用于 logits。整页部分必须与准入时持有的物理页逐一相同。
   仅有准入租约、缓存已淘汰或可恢复整页发生变化时，留到调度位置重新查找。
2. 对每个前序行，检查已提交历史加本次输入，包含 Decode 正在追加的上一个生成 Token。已经缓存的连续完整页只移动 LRU。
   对其后的新边，如果和候选提示的公共前缀达到或超过候选当前命中长度，就在这里结束组。
   等长时也可能改变字典序相邻节点的选择，进而改变部分页 COW 来源。公共长度为零的独立分支可以同行。
3. 用前序可能新增的缓存条目数和整批物理页需求上界检验剩余空间。部分尾页按独占新页收费，
   不提前抵扣请求结束后才释放的空间。候选按剩余整个提示估算，未完成的前序块也按可能发布计算。
   不能保证无淘汰时回到正常顺序，后续批量空间规划、COW 复制及回滚继续走已有路径。
4. 通过检查才创建上下文并持有 KV 引用。记录原始页号和 Token 的只读快照，不额外持有页引用。
   前序结果逐行发布后，轮到该请求时再按原始页号触碰 LRU 和累计命中或未命中。即使批量追加已经替换尾页，
   触碰的仍是查找时的缓存来源。提交的历史不包含刚采样的 Token。
5. 预览失败不影响后续调度。失败回滚保持追加前的 KV，取消、释放或清空时丢弃未完成的恢复记录。
   为避免未检查的行引入物理淘汰，提前恢复后只继续接收通过同样检查的新请求。

这是保守判定。缓存已满、长历史、相同提示或可能改变匹配的分支仍可能切批。每个候选要遍历前序行，
最坏情况下检查成本随批量大小呈平方增长，并与历史长度相关。尚未针对大批量长上下文做索引加速。

## 验收口径

对照为本地提交 f6ca44a 的独立 Worker。Windows、i9-13980HX、MSVC Release、AVX-VNNI、Fixed 4 线程，
亲和掩码 0x55，SmolLM2-135M-Instruct G64 W8A8，最大批量 8，预算 256，chunk 32，16 Token 页，
128 个物理页，缓存容量 0 或 48 页。四条不同的 32 Token 提示循环，每请求生成 8 个 Token。冷缓存每个测量窗口从空开始，
热缓存预先发布四条提示。每轮轮换运行顺序，使用同一到达轨迹和输出 ID 参考。每版主测 1728 个请求，复测 768 个。

**组批率**为进入纯 Prefill 或混合批次的提示 Token 数，除以扣去前缀复用后实际计算的提示 Token 数。
Decode Token 不计入。开环测量以一次调度中的 Prefill 和 Decode 混合执行为主。四个提示首次进入冷缓存后，
其余请求通常只追加 1 个提示 Token。96 请求中冷缓存实际计算 220 个，热缓存计算 96 个。
前一版缓存开启时组批率为 0。表中为旧 → 新，TTFT 从计划到达算起，TPOT 为请求内生成间隔平均值。
每点两轮汇总 192 个请求，单位 ms。P99 对少量长尾样本敏感。

| req/s | 缓存 | 新组批率 | TTFT P50 | TTFT P95 | TTFT P99 | TPOT P50 | TPOT P95 | TPOT P99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|12|冷|79.1%|52.7 → 29.5|138 → 91|249 → 155|26.9 → 22.3|56.8 → 55.9|84.9 → 68.8|
|12|热|72.9%|48.6 → 21.2|92.6 → 104.8|459 → 272|27.3 → 14.9|43.0 → 47.8|124.9 → 90.9|
|64|冷|84.3%|2084 → 1125|3883 → 2127|4355 → 2305|43.9 → 36.4|62.7 → 48.0|91.8 → 60.6|
|64|热|99.0%|1502 → 496|5607 → 2256|6028 → 2421|42.6 → 35.6|88.3 → 57.6|96.0 → 61.7|
|128|冷|84.1%|4185 → 2436|7511 → 4759|7938 → 5030|46.72 → 46.75|87.8 → 87.4|161.9 → 92.3|
|128|热|99.0%|2501 → 1153|4509 → 2286|4844 → 2473|48.1 → 34.0|66.0 → 41.0|73.9 → 41.4|

饱和吞吐为按完成时间截取中间约 60% 窗口，筛选积压时间占比至少 90% 的最高两档到达率，取输出 Token/s 中位数。
两轮主测的逐窗口计数见 [P11.7.5](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/base.csv) 与 [P11.8.1](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/final.csv)。

| 缓存 | 主测 96 请求 / seed 1166 | 变化 | 复测 64 请求 / seed 1181 | 变化 |
|---|---:|---:|---:|---:|
|关闭|123.4 → 108.3|−12.2%|209.2 → 210.2|+0.5%|
|冷|136.7 → 193.4|+41.5%|302.5 → 471.6|+55.9%|
|热|153.4 → 245.5|+60.0%|297.6 → 447.9|+50.5%|

热缓存复测新版在 64 req/s 仅 73.9% 时间积压，因此热缓存复测两版只比较共同达标的 128 req/s。
[复测配置](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/repeat-manifest.json)、[旧版明细](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/repeat-base.csv)、[新版明细](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-prefix-batching/repeat-final.csv)。
两次负载的数量及主机状态不同，表中的变化只在同一轮内计算。关闭缓存时没有调用提前恢复逻辑，
组批率保持一致，但主测 12 req/s 的 TTFT P99 从 1652 增至 7270 ms，高负载吞吐下降未在复测中重现。
没有测量同时期 CPU 频率或系统争用，不能确定具体原因。热缓存低负载 P95 上升及 128 req/s 冷缓存 TPOT 持平也需要保留。
不把本机的收益外推到其他 CPU、提示分布和高淘汰压力场景。

## 验证与使用

- 在两次实验共 30 组配对窗口内比较请求 ID、到达时间、全部输出 ID、前向量、缓存命中和未命中、
  复用量、缓存条目数、发布与查询次数、淘汰次数、COW 页数和复制字节。无批量回退。
  这组负载容量充足，淘汰顺序另由小容量单测验证。
- 同时提交四条独立提示的[使用例子](../cpu-prefill-acceptance/README.md)在本版冷、热各完成一次纯 Prefill 批次。
  第一次计算 128 个提示 Token，第二次复用 124 个并计算 4 个。
- Windows 和 Linux WSL 均运行完整 CTest。KVManager 测试覆盖等长匹配、准入租约、物理压力、
  缓存压力、写时复制失败回滚和延迟触碰后的淘汰顺序。Engine 测试覆盖同批发布依赖、Decode 扩展页、混合批次及释放。
- 两个平台分别将原 Prefill 验收的 240 行完整 FP32 logits 与本平台 P11.7.5 对照，逐字节一致。
  staged 模式在 7/16 Token 页、0/16/17/31 Token 复用、纯 Prefill 和混合首步下，
  比较每次追加末行与后续四步 Decode 的所有 49152 个 logits，每平台 320 行与独立 Dense 逐请求执行逐字节一致。
  不比较提示内部未投影的位置，也不要求跨平台浮点逐位相同。

在两个独立 Release 目录中分别构建 f6ca44a 和当前代码，使用相同工具链和 native 选项。
更换版本后完整重编包含 ModelRunner 的目标。复现示例使用 Windows 开发者终端。

```powershell
cmake -S . -B build-final -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_BUILD_BENCHMARKS=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON
cmake --build build-final
ctest --test-dir build-final --output-on-failure
python -m unittest discover -s miniprefix/tests -p 'test_*.py'
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
$samples = "docs/benchmarks/int4-objective/samples.txt"
$env:MINIPREFIX_CPU_POLICY = "blocking"
./build-final/miniprefix/miniprefix_quantized_compare.exe $model $samples staged
./build-final/miniprefix/miniprefix_quantized_compare.exe $model $samples prefill build-final/final.bin
./build-base/miniprefix/miniprefix_quantized_compare.exe $model $samples prefill build-final/base.bin
python -c "from pathlib import Path; a,b=[Path('build-final/'+p+'.bin').read_bytes() for p in ('base','final')]; assert len(a)==47185920 and a==b"
python -m miniprefix.benchmarks.cpu_sustained build-final/miniprefix/miniprefix_worker.exe $model build-final/current.gz --reference build-base/miniprefix/miniprefix_worker.exe build-final/ref.gz --track-prefill --verify-cache --rates 12 64 128 --seed 1166 --requests 96 --repeats 2 --mask 0x55
python -m miniprefix.benchmarks.cpu_sustained build-final/miniprefix/miniprefix_worker.exe $model build-final/repeat.gz --reference build-base/miniprefix/miniprefix_worker.exe build-final/ref-repeat.gz --track-prefill --verify-cache --rates 64 128 --seed 1181 --requests 64 --repeats 2 --mask 0x55
```
