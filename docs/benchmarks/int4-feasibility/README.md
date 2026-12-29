# P10.6 · SmolLM2 的 W4A8 可行性

基于 [P10.5.5](../decode-adaptive/README.md) 的 `778da35`。硬件为 i9-13980HX，
Windows、MSVC Release、AVX2 构建，运行时选择 AVX-VNNI。两种精度都从同一份
SmolLM2-135M-Instruct 的 FP32 MPFX 权重直接量化，使用 128 个 K 元素一组的对称量化。
输入嵌入、归一化、KV 和输出 logits 保留 FP32。两组均量化 LM Head。

## 结论

在这台机器的短上下文单请求 Decode 中，压缩收益覆盖了解包成本。两次独立实验的
配对加速中位数都约 1.48×。但 G128 全投影 W4A8 的首选 token 与 W8A8 仅有
43.6% 一致，建议保留实验开关，优先评估较小分组与保留高精度的敏感层，再决定是否推广。

### Decode 与存储

| 指标 | W8A8 | W4A8 |
|---|---:|---:|
| 首轮 ms/步 | 8.3344 | 5.6617 |
| 首轮 token/s | 119.98 | 176.63 |
| 干净构建复测 ms/步 | 8.4422 | 5.6243 |
| 干净构建复测 token/s | 118.45 | 177.80 |
| 打包矩阵含缩放系数 MiB | 132.62 | 68.49 |
| 模型常驻权重 MiB | 240.75 | 176.62 |
| 复测进程工作集 MiB | 252.77 | 187.81 |
| 复测进程私有提交 MiB | 249.61 | 184.48 |
| 复测峰值工作集 MiB | 759.37 | 695.20 |

两轮分别赢得 12/12 对，先按同一文本、轮次求 W8 耗时除以 W4 耗时，再取中位数，
分别为 1.4797×、1.4835×。打包矩阵节省 48.4%，模型常驻权重节省 26.6%。
两者均有约 108.13 MiB 未量化的输入嵌入和归一化权重，A8 工作区均为 50,688 字节。
加载时仍需 FP32 源文件和临时内存，不应按常驻权重估算启动峰值。

### 访存收益与解包代价

| 复测单线程微基准 | W8A8 | W4A8 | 配对耗时比 W4/W8 |
|---|---:|---:|---:|
| 热缓存 128×64 GEMV | 83.86 ns | 115.48 ns | 1.375 |
| 大矩阵只读校验 | 5.316 ms | 2.589 ms | 0.474 |
| 大矩阵 GEMV | 4.417 ms | 3.004 ms | 0.668 |

热缓存下压缩路径多用约 32 ns/面板。大矩阵只读的有效读取速率分别为
19.53 和 20.65 GB/s，W4 的主要收益来自少读取字节。换成完整点积，W4 的收益缩小。
校验和与 GEMV 的指令序列不同，不能用两个时间相减推算纯解包耗时。
复测按打包权重字节数除以每步耗时，模型有效权重吞吐为 16.47 和 12.77 GB/s。
未采集内存控制器计数器，上述速率不代表 DRAM 总线实际流量或饱和度。

### 逐位置数值差异

| 样本 | MAE | RMSE | 最大绝对误差 | 平均余弦 | Top-1 相同 |
|---|---:|---:|---:|---:|---:|
| 英文 | 1.9973 | 2.5425 | 18.2830 | 0.9585 | 17/65 |
| 中文 | 2.4022 | 3.1353 | 22.2575 | 0.9101 | 32/65 |
| Python | 2.1901 | 2.7828 | 16.8830 | 0.9341 | 36/65 |
| 含 Prefill 末位 | 2.1965 | 2.8307 | 22.2575 | 0.9343 | 85/195 |
| 仅 Decode | 2.1951 | 2.8308 | 22.2575 | 0.9336 | 83/192 |

每种精度下多线程与单线程结果逐位一致，两次实验的逐位置误差 CSV 完全相同。
固定输入隔离了采样分歧，但权重变化仍会改变后续隐藏状态和动态激活缩放。
三段文本不足以评估生成质量，尚未测困惑度或自由生成。
本目录为首轮原始数据，[repeat](https://github.com/Matt14-mander/TinyInfer/tree/benchmarks-archive-v1/docs/benchmarks/int4-feasibility/repeat) 为干净构建复测，可将该目录传给分析脚本。

## 实验路径

```cpp
using namespace tinyinfer::cpu;
auto model = load_mpfx_decoder("model.mpf", 96, WeightLayout::Int4K4, {128, false});
auto ctx = model.plan.create_context();
```

每个输出列的每个 K 组存一个 FP32 缩放系数。W4 取该组绝对最大值除以 7，
四舍五入到 [-7, 7]，零组使用单位缩放。将编码加 8，列 c 和 c+32 分别存入低、高半字节，
每列连续排列四个 K 值。SIMD 从一个 32 字节向量提取两组权重，在寄存器中减 8，
复用现有 INT8 点积和 FP32 缩放。标量回退独立读取半字节。未保留展开后的 INT8 矩阵。

原型要求量化矩阵的 K 为 4 的倍数、N 为 64 的倍数，支持 G32/G64/G128。
通过现有 A8 workspace 自动启用，支持联合投影。Prefill 逐行复用同一内核，
尚未针对多行复用解包结果。没有新增离线 INT4 格式，MPFQ 的读写保持原状。

## 测量方法

- `micro.csv` 同一单线程工作区，激活量化与权重打包均在计时外。128×64 热面板
  每轮重复 30,000 次。2048×49152 大矩阵每轮计算一次 GEMV，另测只读权重与缩放系数
  并累加校验和。每项预热一轮、交替顺序测 11 轮，输出校验和用于发现结果不稳定。
  热面板比较包含访存、解包、点积与缩放，差值是解包路径的净代价，无法单独计数指令周期。
- `memory.csv` 每种布局独立启动三个进程，加载后运行 32+64 token，释放返回的 logits 后
  用 GetProcessMemoryInfo 采样。模型字节数按实际矩阵存储、输入嵌入和归一化系数计算，
  不含 KV、工作区与容器开销。峰值包含加载和量化时的 FP32 源权重。
- `decode.csv` 同进程驻留两份模型，共用 16 线程 Hybrid 池和 40 µs 上限的自适应等待。
  联合派发开启，Q/K/V/O/Up/Gate/Down/Head 分别请求 6/1/1/6/9/9/9/16 线程。
  英文、中文、Python 各预热一轮，随后每篇交替先后顺序测 4 对，共 12 对。
  每轮先 Prefill 32 token，再强制输入后续 64 个原文 token。计时仅含 Decode 调用，
  报告轮均耗时的中位数，吞吐取倒数。每次运行都逐位核对本精度无池单线程的输出。
- `logits.csv` 第 0 步为 Prefill 末位，1–64 为 Decode。每步比较全部 49,152 个 FP32 logits，
  参考值为 W8A8。汇总 RMSE 对所有元素的平方误差求均值后开方，余弦取位置均值。
  Top-1 一致率描述两个模型在相同上下文的首选 token 重合程度，不代表任务准确率。

## 复现

在仓库根目录的开发者 PowerShell 中使用已配置的 Release 构建。

```powershell
cmake --build build-decode-native --target tinyinfer_int4_bench
$d = 'build-decode-native/int4-results'
New-Item -ItemType Directory -Force $d
$exe = 'build-decode-native/benchmarks/tinyinfer_int4_bench.exe'
$model = 'build-miniprefix-models/smollm2-135m-instruct/model.mpf'
$texts = 'docs/benchmarks/int8-quality/samples.txt'
& $exe micro | Set-Content "$d/micro.csv" -Encoding ascii
'mode,packed_bytes,model_bytes,workspace_bytes,vnni,working_set,private_bytes,peak_working_set' |
    Set-Content "$d/memory.csv" -Encoding ascii
foreach ($mode in 'w8a8','w4a8','w4a8','w8a8','w8a8','w4a8') {
    & $exe $model $texts $mode | Add-Content "$d/memory.csv" -Encoding ascii
}
& $exe $model $texts compare "$d/logits.csv" | Set-Content "$d/decode.csv" -Encoding ascii
python docs/benchmarks/int4-feasibility/analyze.py $d
```
