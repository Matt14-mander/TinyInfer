# P10.2 · CPU 离线 INT8 检查点

MPFQ0001 保存已打包的 TinyInfer CPU Llama 权重。适用于 [P10.1](../int8-quality/README.md) 的 32、64、128 分组以及 INT8 或 FP32 LM Head。原始 MPFX0001 和 MiniPrefix 的加载方式不变。MPFQ 未接入 MiniPrefix 的 CPU/CUDA runner。

## 导出与加载

在原生 CPU Release 构建中启用 examples 和 benchmarks。新文件路径必须尚不存在。转换需要原始 FP32 模型，运行离线文件不需要原始模型。文本分词仍需与模型匹配的分词器。

```powershell
cmake --build build-decode-native --target tinyinfer_mpfx_quantize tinyinfer_mpfx_decode tinyinfer_checkpoint_bench
$model='build-miniprefix-models/smollm2-135m-instruct'
$fp="$model/model.mpf"
$q="$model/model-g128.mpfq"
$bench='./build-decode-native/benchmarks/tinyinfer_checkpoint_bench.exe'
./build-decode-native/examples/tinyinfer_mpfx_quantize.exe $fp $q 128 int8
./build-decode-native/examples/tinyinfer_mpfx_decode.exe $q 1 123 567
& $bench check $fp $q
$mixed="$model/model-g64-fp32.mpfq"
./build-decode-native/examples/tinyinfer_mpfx_quantize.exe $fp $mixed 64 fp32
& $bench check $fp $mixed
```

```cpp
using namespace tinyinfer::cpu;
export_int8_mpfx("model.mpf", "model.mpfq", {128, false});
auto model = load_mpfx_decoder("model.mpfq", 256);
auto settings = model.plan.int8_options();
auto ctx = model.plan.create_context();
auto logits = ctx.prefill({1, 123, 567});
```

不传容量时使用文件中的上下文上限。可缩小容量，但不能超过上限。加载入口按文件魔数识别。显式传入 WeightLayout 的重载只接受原始 MPFX，避免重新打包或静默覆盖已保存的选项。int8_options() 对无量化计划返回空值。

## 文件格式

小端、IEEE 754 FP32，不序列化 C++ 对象或指针。无对齐填充。矩阵形状和存储顺序由版本和模型配置唯一决定。

| 字节偏移 | 内容 |
|---:|---|
| 0 | 8 字节 ASCII MPFQ0001 |
| 8 | 8 个有符号 32 位整数，依次为层数、隐藏维度、中间维度、注意力头数、KV 头数、词表大小、上下文上限、EOS ID |
| 40 | 两个 FP32，RMS epsilon、RoPE theta |
| 48 | uint32 标志，bit 0 表示原始头和嵌入共享，bit 1 表示 FP32 头，其余位为零 |
| 52 | uint32 分组大小，32、64 或 128 |
| 56 | 权重区 |
| 文件末尾 8 字节 | uint64 FNV-1a，覆盖从偏移 8 到权重区末尾的字节，用于检测意外损坏，不提供来源认证 |

先存 FP32 输入嵌入 [V,H]、最终归一化 [H]、LM Head [H,V]。即使原始权重绑定，也独立存储已打包的输出头。每层依次存注意力和 FFN 的两个 FP32 归一化向量，再存 Q、K、V、O、Up、Down、Gate。

每个 INT8 投影 [K,N] 先写 K×N 个有符号字节，再写 ceil(K/G)×N 个 FP32 缩放系数。面板宽 64，最后一个面板按真实宽度紧凑存储。FP32 输出头在列数可被 64 整除时按 Panel64 存储，否则按行主序存储。文件总大小等于计划的模型权重有效载荷加 64 字节。

加载器在分配前校验模型配置和推导后的精确长度。读取时验证浮点有限、缩放系数为正、INT8 不含 −128，再校验完整性。直接读入计划最终持有的 Tensor 和向量，无需构建 FP32 投影图或在线重新量化。导出器仍需先加载源模型，再逐矩阵量化，不属于低内存流式转换。


## SmolLM2-135M-Instruct 验收

Windows、MSVC Release、AVX2。对 G128 INT8 头和 G64 FP32 头分别使用相同量化选项在线加载 FP32 文件，与各自离线文件比较。提示长度为 1、4、15、32、33，每次检查 prefill 末位和 8 步固定输入 decode。两个配置各 45 次输出，合计 4,423,680 个 logits 逐字节一致。该测试验证序列化保真度，与 FP32 的质量差异见 P10.1。

G128 INT8 头的 [原始数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/offline-int8/load.csv) 来自 6 轮交替次序的独立进程，每项报告中位数。

| 指标 | 在线量化 | 直接加载 MPFQ |
|---|---:|---:|
| 文件大小 MiB | 513.15 | 240.75 |
| 截至加载完成的进程峰值工作集 MiB | 755.46 | 244.94 |
| 加载耗时 ms | 5168.73 | 1732.14 |
| 从加载开始到首个 logits 向量 ms | 5248.50 | 1805.56 |

离线加载耗时降低约 66.5%，峰值工作集下降约 67.6%。两者加载完成后的打包矩阵均为 139,057,152 字节，另有嵌入和归一化权重。收益来自省去启动时的 FP32 中间权重和重复量化。G64 FP32 头文件为 339,436,864 字节，仅做数值检查。

峰值取自 Windows GetProcessMemoryInfo，在创建上下文前采样。首个输出时间包括创建容量 41 的上下文和单 token prefill，排除进程启动、分词及采样。未清空操作系统文件缓存。结果不代表冷盘延迟或稳态生成吞吐。

接续上方 PowerShell 示例复测：

```powershell
$dir='build-decode-native/p102'
New-Item -ItemType Directory -Force $dir | Out-Null
'mode,file_bytes,packed_bytes,peak_bytes,load_ms,first_ms' | Set-Content -Encoding ascii "$dir/load.csv"
foreach ($round in 0..5) {
    foreach ($slot in 0..1) {
        if (($round+$slot)%2) { $line = & $bench offline $q } else { $line = & $bench online $fp }
        if ($LASTEXITCODE) {exit 1}
        $line | Add-Content -Encoding ascii "$dir/load.csv"
    }
}
```
