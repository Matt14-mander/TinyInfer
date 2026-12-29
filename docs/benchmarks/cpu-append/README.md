# P11.1 · CPU Decoder 事务追加验证

基于 P10.7.4 的 9756b96。使用 [五精度验收](../cpu-acceptance/README.md) 同一份
SmolLM2-135M-Instruct、G64 配置和 mix_mid.plan。Windows MSVC Release native，
四线程 Fixed，整数激活启用联合 Decode。取冻结语料的英文、中文和 Python 各 96 个 Token。

每种精度独立生成参考序列，先 prefill 第一个 Token，再逐个 decode 其余 95 个。
在另一个上下文中以 1、2、3、4 个 Token 分别开始四次重放，之后每次追加 4 个。
每次重放前 reset，内部 chunk_size 为 3。这样每个位置恰好作为一次 append 的末位，
且每次 4 Token 追加都跨两个内部块。对照所有 49,152 个 FP32 logits 的原始字节，
并检查已提交长度、内部块数及 Prefill 不进入联合 Decode。对 3 个不足 96 的重放尾部
再自动追加一个 Token，确认 Decode 能使用此前的 KV。额外检查未重复计入 CSV。

|模式|逐位置相同|追加后单步检查|
|---|---:|---:|
|FP32|288/288|9/9|
|W8A32|288/288|9/9|
|W8A8|288/288|9/9|
|W4A8|288/288|9/9|
|混合 INT4/INT8|288/288|9/9|

[逐位置记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-append/positions.csv) 中 position 是提交后的长度，start 是提交前的长度。
结果仅表明当前构建中同一精度路径的分块等价性，不衡量量化误差或跨平台一致性。

## 回滚边界

每次 append 是一个事务。所有 Token 与容量先验证，KV 仅写入已提交前缀之后的行。
最后位置的 logits 成功计算并通过有限值检查后才发布长度和 profile。失败时已有前缀可继续使用。
未提交区域无需复制或清零，重试时各层先写后读，因果注意力不能读取重试末位之后的残留行。
projected_rows() 记录实际发生的工作，可能包含失败调用。已完成的权重校验与预热也不回退。
多个成功的外部调用之间没有联合事务，跨请求批次回滚不在本阶段范围。

Windows CTest 63/63、Ubuntu WSL2 的 mpfx_decoder 和 incremental_decode 2/2、
Python benchmark 测试 39/39。覆盖越界、非法输入、失败时 profile 保持、分配失败、
映射权重在第二块校验失败、替换内容重试、单 Token Prefill 与自动 Decode 路由。

## 复现

按[使用指南](../../cpu-quantized-inference.md)准备模型并构建 tinyinfer_int4_bench。
从根目录用 PowerShell 执行，程序遇到不一致即返回非零状态。

```powershell
Get-Content docs/benchmarks/int4-objective/samples.txt -First 3 | Set-Content build-cpu/append-input.txt -Encoding ascii
./build-cpu/benchmarks/tinyinfer_int4_bench.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-cpu/append-input.txt verify-append docs/benchmarks/int4-objective/mix_mid.plan | Set-Content build-cpu/positions.csv -Encoding ascii
if ($LASTEXITCODE) { throw "append mismatch" }
Compare-Object (Get-Content docs/benchmarks/cpu-append/positions.csv) (Get-Content build-cpu/positions.csv)
```
