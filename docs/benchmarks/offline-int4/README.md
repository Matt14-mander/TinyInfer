# P10.6.5 · CPU 离线 INT4 与混合精度部署

从 [P10.6.4](../int4-objective/README.md) 的 `d544db9` 出发，
在 TinyInfer CPU Llama 解码路径增加 MPFQ0002。原始 MPFX0001 和
[MPFQ0001](../offline-int8/README.md) 仍按旧格式加载。
新格式可以脱离原 FP32 权重和选层文件直接推理。文本输入仍需匹配的分词器。
本次没有修改 MiniPrefix 的 CPU/CUDA runner。

## 导出与部署

构建使用启用了 examples 和 benchmarks 的 MSVC Release 目录。导出拒绝覆盖已有文件。

```powershell
cmake --build build-decode-native --target tinyinfer_mpfx_quantize tinyinfer_mpfx_decode tinyinfer_checkpoint_bench
$src='build-miniprefix-models/smollm2-135m-instruct/model.mpf'
$plan='docs/benchmarks/int4-objective/mix_mid.plan'
$bin='./build-decode-native/examples'
& "$bin/tinyinfer_mpfx_quantize.exe" $src model-mixed.mpfq --int4-plan $plan
& "$bin/tinyinfer_mpfx_quantize.exe" $src model-g64.mpfq 64 int4
& "$bin/tinyinfer_mpfx_decode.exe" model-mixed.mpfq 1 123 567
```

```cpp
using namespace tinyinfer::cpu;
auto selection = read_int4_plan("mix_mid.plan");
export_int4_mpfx("model.mpf", "model-mixed.mpfq", selection);

// Deployment only needs the exported checkpoint.
auto model = load_mpfx_decoder("model-mixed.mpfq", 256);
auto ctx = model.plan.create_context();
auto logits = ctx.prefill({1, 123, 567});
```

计划文件首行是分组大小、层数、打包矩阵预算字节数、INT8 输出头开关。
随后每行给出从零开始的层号和投影编号。预算包括分组缩放系数，排除
FP32 输入嵌入和归一化参数。导出前核对预算，文件只保留实际使用的精度配置。
低、中、高使用 P10.6.4 的三个联合目标计划。高档的纯 KL 和联合计划相同。

## MPFQ0002 文件布局

使用小端序、IEEE FP32，无对齐填充。主机不支持小端时拒绝加载。

| 字节偏移 | 内容 |
|---|---|
| 0 | 8 字节 ASCII 魔数 MPFQ0002 |
| 8 | 8 个 int32，层数、隐藏宽度、中间宽度、Q 头数、KV 头数、词表、上下文上限、EOS |
| 40 | 两个 FP32，RMS epsilon 和 RoPE theta |
| 48 | uint32 标志，bit 0 绑定嵌入，bit 1 FP32 输出头，bit 2 INT8 输出头。后两位互斥，均为 0 表示 INT4 |
| 52 | uint32 分组大小，支持 32、64、128 |
| 56 | 每层一个字节，bit 0–6 对应 Q、K、V、O、Up、Gate、Down。1 表示 INT8，0 表示 INT4，bit 7 保留 |
| 56 + 层数 | FP32 输入嵌入、最终归一化向量、输出头，随后为各层权重 |
| 文件末尾 8 字节 | FNV-1a 64 校验，覆盖魔数之后至校验值之前的字节，仅用于检测损坏 |

每层先写两个 FP32 归一化向量，再按解码器构造顺序写 Q、K、V、O、Up、**Down、Gate**。
掩码编号沿用 Projection 枚举，注意与文件中最后两个矩阵的顺序不同。
绑定输出头仍存独立打包的转置权重。每个整数矩阵先存代码，再存
`ceil(K/group) × N` 个 FP32 正缩放系数。

- INT4 直接写 K4 面板。K 必须为 4 的倍数，N 为 64 的倍数。每个面板将相距 32 列
  的数配对，低半字节在前，代码为量化整数加 8，范围 1–15。
- INT8 在导出阶段完成 W8A8 预交错。每个组内的完整块采用
  `[K/4,32,4]`，尾部遵循现有 CPU 内核约定。禁止代码 −128。
- FP32 输出头沿用 Panel64，宽度不对齐时回退行主序。
- 加载前由配置与精度掩码推导文件长度。直接读入权重自有缓冲区并检查代码、
  缩放系数及校验和，无需构造 FP32 权重图、重新量化或交错。
  当前仍需读取并校验整个文件，未使用 mmap。上下文自动开启 A8。

## SmolLM2-135M-Instruct 实测

Windows、i9-13980HX、MSVC Release、AVX-VNNI。每个配置独立导出，
在线路径读取原始 MPFX，按同一份计划量化。离线路径只读 MPFQ0002。
各自预热文件缓存一次，再交替顺序启动 6 对独立进程。各列分别取中位数。
加载计时覆盖读文件、校验、构造计划及在线路径必要的量化与交错。
首次推理计时包含上下文和 16 线程池创建、首篇英文前 32 个 token 的 Prefill
及贪心选取首 token。总耗时从开始加载算起，不含启动进程、分词、一次性导出。
峰值是 Windows 进程截至首 token 的峰值工作集，不等同于稳态用量或 GPU 显存。

| G64 配置 | 文件 MiB | 加载 ms | 峰值 MiB | 加载后首次推理 ms | 加载至首 token ms |
|---|---:|---:|---:|---:|---:|
| 纯 INT4 在线 | 513.15 | 2140.83 | 698.86 | 100.08 | 2238.61 |
| 纯 INT4 离线 | 180.28 | 535.44 | 190.75 | 99.31 | 640.33 |
| 低档在线 | 513.15 | 2020.53 | 716.39 | 102.78 | 2115.90 |
| 低档离线 | 197.78 | 584.98 | 208.27 | 107.45 | 687.43 |
| 中档在线 | 513.15 | 1722.37 | 720.38 | 99.25 | 1820.91 |
| 中档离线 | 201.79 | 554.66 | 212.28 | 96.30 | 650.96 |
| 高档在线 | 513.15 | 1466.97 | 728.41 | 87.36 | 1554.33 |
| 高档离线 | 209.81 | 399.65 | 220.31 | 80.62 | 480.27 |

中档文件缩小 60.7%，加载耗时降低 67.8%，峰值减少 508.10 MiB，
加载至首 token 耗时降低 64.3%。主要收益来自省去启动时的在线转换。
加载后的计算布局相同，低档的首次推理还略慢。不同档位依次测量，
CPU 频率和文件缓存会影响绝对值，不能据此断定高档比低档加载更快。
这组实验只反映热文件缓存下的新进程启动，不代表冷盘延迟。

[完整记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/offline-int4/load.csv) 包含加载时和首 token 时两次峰值采样，
[汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/offline-int4/summary.csv) 同时保留打包矩阵大小。
[一致性校验](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/offline-int4/logits.csv) 使用上一阶段 15 篇冻结文本，每篇重置上下文，
比较 32 token Prefill 末位和固定原文 64 步 Decode。每档 975 个位置，
四档共 3,900 个位置，每个位置的 49,152 个 FP32 logits 均逐字节相同。
参考为同配置在线量化，不能据此推断与 FP32 原模型无误差。

## 复现基线

```powershell
$py='./build-miniprefix-env/Scripts/python.exe'
& $py -B benchmarks/int4_deploy.py build-decode-native/deployment-results --build build-decode-native --model $src --weights build-decode-native/new-exports
& $py -B benchmarks/int4_deploy.py docs/benchmarks/offline-int4
```

第一条 Python 命令需要新的导出路径，第二条仅重算已保存的 CSV。
模型文件保留在本地构建目录，不纳入版本控制。
