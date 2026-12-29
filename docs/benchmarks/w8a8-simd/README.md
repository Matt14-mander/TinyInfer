# P10.5 · W8A8 整数点积

[动态激活量化](../w8a8/README.md) 的执行选项保持在 DecodeContext 内。原来的 W8A32 仍为默认精度。只有显式开启 W8A8 时才会选择整数点积内核。MPFX 和 MPFQ 的权重及 Scale 格式没有变化。

```cpp
using namespace tinyinfer::cpu;
auto model = load_mpfx_decoder("model-g128.mpfq", 256);
auto ctx = model.plan.create_context();
ctx.enable_w8a8();  // Auto
auto selected = ctx.w8a8_kernel();
auto logits = ctx.prefill({1, 123, 567});
ctx.reset();
ctx.enable_w8a8(true, W8A8Kernel::Scalar);
```

- Auto 优先使用 AvxVnni，其次 Avx2、Scalar。可用 `w8a8_kernel_available` 查询。强制选择不可用内核会抛出 invalid_argument。切换内核前须清空 KV，切换失败保留原工作区。
- 沿用工程的编译策略，通用构建仅使用标量，原生 AVX2 构建要求主机和操作系统已经支持 AVX2。支持 VNNI intrinsic 的 MSVC 原生构建检查 CPUID 7.1 EAX bit 4 后才会选择 AVX-VNNI，其他编译器还要求定义 __AVXVNNI__。无需 AVX-512。不同机器部署时应使用匹配的构建。
- 连续输入每次量化 8 个 FP32 值。用截断后的小数部分判定半整数，保持与 std::round 的舍入方向一致。跨步输入和不足 8 个元素的尾部继续标量量化。
- 从 Panel64 每次读取 4 行 × 32 列，交错成同一列的 4 个权重。Decode 在寄存器内直接使用，Prefill 先在每个工作线程最多 4 KiB 栈空间中重排当前组，再按两行复用。少于 32 列的尾部、深度不能被 4 整除的最后一组使用标量点积。没有额外的整模型权重副本。
- 两条内核都用 abs(x) 乘 sign(x) × w，利用权重禁止 −128 的约束。AVX2 使用 VPMADDUBSW、VPMADDWD 和 VPADDD，每对乘积的绝对和最多 32258，不会触发 INT16 饱和。AVX-VNNI 使用 VEX 编码的 VPDPBUSD。组内 INT32 累加上限为 2064512。还原输出列顺序后按 P10.4 的组顺序乘两个 Scale 并累加 FP32。

## 真实性能

SmolLM2-135M-Instruct，MPFQ G128 INT8 LM Head。Windows、MSVC Release、原生 AVX2、未绑核。基准程序在修改内核前使用 f8d94a4 的库单独构建，唯一的基准入口扩展是加载离线模型后调用 `ctx.enable_w8a8()`。两条 SIMD 路径使用新构建强制选择，另验证 Auto。三个版本各 3 个独立进程，按 scalar/avx2/vnni、vnni/scalar/avx2、avx2/vnni/scalar 轮换顺序。

每进程依次运行单线程及 Hybrid 16 线程，提示长度为 8、32、33。每种组合预热一轮、记录五轮。Prefill 分长度统计 15 次中位数，Decode 取三种长度共 45 个轮内 8 步均值的中位数。计时不含模型加载、上下文创建、分词或采样。短时本机测试受频率与线程唤醒影响，不能直接与其他轮次的绝对延迟比较。

| 线程 | 内核 | Prefill 8 ms | Prefill 32 ms | Prefill 33 ms | Decode ms/步 | Prefill 32 加速 | Decode 加速 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | P10.4 | 157.360 | 621.568 | 589.591 | 31.330 | 1.00× | 1.00× |
| 1 | AVX2 | 63.364 | 204.667 | 205.559 | 23.030 | 3.04× | 1.36× |
| 1 | AVX-VNNI | 49.251 | 141.059 | 159.302 | 19.847 | 4.41× | 1.58× |
| 16 | P10.4 | 58.836 | 166.418 | 188.852 | 21.063 | 1.00× | 1.00× |
| 16 | AVX2 | 37.605 | 102.073 | 120.158 | 18.923 | 1.63× | 1.11× |
| 16 | AVX-VNNI | 34.568 | 110.955 | 122.175 | 17.452 | 1.50× | 1.21× |

单线程 AVX-VNNI 在本轮所有长度上中位耗时最短。Hybrid 16 线程下 AVX2 在 32 和 33 token 的 Prefill 更快，AVX-VNNI 的 Decode 更快。自动分派依据编译支持和硬件能力，未按提示长度或线程数引入特殊阈值。此轮只对照 W8A8 标量基线，不据此判断 W8A8 与 W8A32 谁更快。

## 数值验证与复测

每进程导出 2 种线程配置 × 3 种提示长度 × 9 个位置（Prefill 末位和后续 8 步固定输入），每个位置 49152 个 FP32 logits。计时轮逐步对比本进程预热结果。9 份二进制输出分别与 P10.4 比较，每份 2654208 个数值逐字节相同。两种线程配置复用相同输入。这项检查验证 W8A8 内核等价性，不衡量相对于 FP32 的模型质量。原始输出 SHA-256 为 `400ae5b6afe5b0e164d0331ba8e603503f80a8fdbb6b99cc84b1ebc8accf514e`。

[原始计时](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a8-simd/results.csv) · [汇总和逐位置核验脚本](compare.py)

```powershell
$d='docs/benchmarks/w8a8-simd'
python "$d/compare.py" "$d/results.csv"
```

以下命令用当前构建内置的标量路径重测。它与历史基线有相同数学语义，但循环布局已有变化。如需复用历史构建，在 scalar 轮次用上述 P10.4 基准可执行程序替换当前程序。输出文件必须是新文件。

```powershell
cmake --build build-decode-native --target tinyinfer_packing_bench
$exe='./build-decode-native/benchmarks/tinyinfer_packing_bench.exe'
$q='build-miniprefix-models/smollm2-135m-instruct/model-g128.mpfq'
$out='build-decode-native/p105-replay'
New-Item -ItemType Directory -ErrorAction Stop $out | Out-Null
'run,variant,threads,prompt,trial,prefill_ms,decode_ms,qkvo_ms,ffn_ms,head_ms' | Set-Content "$out/results.csv" -Encoding ascii
$i=0
foreach ($key in 'scalar','avx2','vnni','vnni','scalar','avx2','avx2','vnni','scalar') {
    $lines = & $exe $q --offline "$out/ab105-$i.bin" $key
    if ($LASTEXITCODE) { throw "failed $key" }
    $lines | Select-Object -Skip 1 | ForEach-Object { "$i,$key,$_" } | Add-Content "$out/results.csv" -Encoding ascii
    $i++
}
python docs/benchmarks/w8a8-simd/compare.py "$out/results.csv" --dumps $out
```
