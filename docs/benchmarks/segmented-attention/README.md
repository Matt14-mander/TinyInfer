# P11.4.3 · W8A8 分段 Paged Attention

## 实现与边界

`cpu-w8a8-paged` 现在默认使用分段计算。Dense 路径仍通过 `prefix()` 取得连续视图。
[分页适配器](../../../miniprefix/src/backend/cpu/paged_decoder_kv.cpp) 按逻辑页顺序生成只读段，
每段记录本层物理 K/V 的首地址和有效行数。描述符在建池时预分配，在串行 Runner 中跨层和请求复用。
原生路径禁止调用 Gather。P11.4.2 的连续工作区只在基准和测试显式选择 Gather 时分配。

[CPU Decoder](../../../src/backend/cpu/incremental_decode.cpp) 在当前层投影和 RoPE 完成后
校验段表是否恰好覆盖当前块末尾。每个查询头按自己的可见长度截断最后一段，
逐段计算 QK 并按绝对 Token 顺序写入 scores。对所有可见分数执行一次 Softmax，
随后按相同逻辑顺序把概率乘 V 累加到每个输出分量。跨页保留 FP32 累加器，
不对页内小计做二次求和。保留原有 scores 和 probabilities 两条线性工作区。

追加前仍一次性准备所有物理页。错误段表、计算或输出分配失败会触发原事务回滚。
本阶段不改变 GQA 分组、位置编码、准入、KV 精度或缓存发布策略。

## 实验口径

Windows、i9-13980HX、MSVC Release native，SmolLM2-135M-Instruct W8A8 G64，FP32 KV。
每个上下文上限单独加载一次模型，同轮各路径共享 DecoderPlan、四线程池与 ProjectionScheduler。
按文件顺序拼接冻结语料中 text 行的 Token，使用前 64、256、512 个。
每个长度下比较 Dense、8/32 Token 页 Gather、8/32 Token 页原生分段。
物理池按一个满长请求配置。页大小也影响跨页 Prefill 的计算块行数。

1. 单线程 Dense 逐 Token 生成参考 logits，五种配置分别重放每个位置，逐字节比较所有 49,152 个 FP32 值。
2. 三轮轮换运行顺序。一次 Prefill 输入长度为上下文上限减 16，随后追加 16 个固定真实 Token。
   再检查每次 Prefill 末位和全部 Decode 结果。任何不一致都使基准失败。
3. 计时开启 DecodeProfile。记录 Prefill 总耗时、16 步平均 Decode 和其中的 Attention 时间。
   Attention 包含段表准备或 Gather、QK、Softmax 和 V 累加。模型加载、建池、上下文创建与
   logits 对照均不计时。单请求 Decoder 基准不包含 Engine 排队和 IPC。
4. 分配器记录单个被测会话的 Tensor 峰值，含 KV 池、Gather、计算工作区及输出。
   单独记录描述符数组。未统计模型权重、参考数据、标准库容器、线程栈和进程 RSS。
   此处单序列满长下物理池与 Dense KV 有效载荷相同。

## 复现

按 [W8A8 Runner](../quantized-runner/README.md) 准备 MPFX 模型，启用 TINYINFER_BUILD_BENCHMARKS。
从项目根目录执行以下 PowerShell 命令。

```powershell
cmake --build build-decode-native --target miniprefix_cpu_attention_bench
./build-decode-native/miniprefix/miniprefix_cpu_attention_bench.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt | Set-Content build-decode-native/attention43.csv -Encoding ascii
if ($LASTEXITCODE) { throw "attention benchmark failed" }
```

## 实测结果

[三轮原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/segmented-attention/runs.csv) 的各项中位数。Prefill 单位为 ms，Decode 与其中的 Attention 单位为 ms/Token。
Tensor 峰值不含单列的段描述符。

|上下文|路径|页大小|Prefill|Decode|Attention|Gather KiB|段描述符 B|峰值 Tensor KiB|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|64|dense|—|189.96|21.528|2.174|0|0|3987.5|
|64|gather|8|226.62|20.828|2.386|96|0|4083.5|
|64|native|8|180.08|17.355|1.321|0|192|3987.5|
|64|gather|32|154.71|17.871|2.118|96|0|4083.5|
|64|native|32|155.33|17.721|1.295|0|48|3987.5|
|256|dense|—|1403.54|31.490|10.414|0|0|12629.0|
|256|gather|8|1746.05|25.948|8.820|384|0|13013.0|
|256|native|8|1472.42|27.208|6.514|0|768|12629.0|
|256|gather|32|1452.63|32.158|10.845|384|0|13013.0|
|256|native|32|1156.06|26.216|5.703|0|192|12629.0|
|512|dense|—|3506.40|23.594|12.935|0|0|24151.0|
|512|gather|8|4194.03|24.713|13.792|768|0|24919.0|
|512|native|8|2658.31|19.273|8.080|0|1536|24151.0|
|512|gather|32|3892.57|35.611|18.581|768|0|24919.0|
|512|native|32|2447.78|17.627|6.816|0|384|24151.0|

六组同页大小对照的 Attention 中位耗时均下降，幅度为 26.14% 到 63.32%。
总 Decode 在五组中下降。256 上下文、8 Token 页的 Attention 减少 26.14%，
总 Decode 却增加 4.86%。三轮样本存在波动，例如 512 上下文、8 Token 页
原生 Decode 从 19.01 到 35.44 ms/Token。以上结果只适用于本次单请求测量，
不能直接外推为 Serving 吞吐或生产环境的最佳页大小。

每个上下文长度下五种配置全位置重放共计 (64 + 256 + 512) × 5 = 4160 次对照。
计时阶段 45 组 × 17 = 765 次额外对照。两阶段全部逐字节一致。
512 上下文节省 768 KiB Gather 缓冲区，8 和 32 Token 页的段表分别占 1536 和 384 字节。

## 事务与数值回归

Windows 全量 CTest 64/64，WSL Ubuntu 22.04 相关 CTest 7/7，MiniPrefix Python 35/35。
覆盖不连续物理页、1/3/8/32 Token 页、部分尾页、多行因果遮罩、GQA、回滚和重试。
原生建池时只允许 K/V 两次 Tensor 分配，阻止重新引入历史 Gather 工作区。

另运行下列命令，在两端分别用单线程 Dense 校验 7 Token 页、交错双请求。
英文、中文和 Python 各 96 Token，两端各通过 288 个单步和 153 个额外分块端点。
[逐位置记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/segmented-attention/positions.csv) 记录每个平台内的等价性，未跨平台比较 logits 原始字节。

```powershell
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf docs/benchmarks/int4-objective/samples.txt paged
```

Linux native 初测在第 2 个位置出现差异。检查汇编发现 GCC 的 Dense 步长点积使用
标量融合乘加，连续 QK 归约则先做向量乘法再依次相加。分段 QK 在 GNU FMA 构建中
显式使用 std::fma 保持一致。修正后复跑通过。性能表来自 Windows MSVC，未启用该分支。
