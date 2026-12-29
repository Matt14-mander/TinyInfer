# P11.6.5 · CPU 解码算子优化与残差融合

## 实现

- 连续 FP32 SwiGLU 的 AVX2 路径每次处理八个元素。保留逐元素标准库指数函数，
  向量化符号分支、分母、除法和门控乘法，沿用稳定的负半轴公式。尾部元素和非连续
  输入仍走标量。支持原地写回 Gate 或 Up。
- 连续 RMSNorm 按原顺序用 FP64 累加平方和。AVX2 每次将四个 FP32 值提升到 FP64，
  依次乘逆均方根和权重，最后转回 FP32。按通道权重或输入为非连续布局时保留原实现。
- `add_rms_norm_out` 在计算平方和的同时写出 FP32 残差，第二遍完成归一化。
  Decoder 在 O 投影之后、FFN 之前使用融合路径。必须保留原始残差供 Down 投影后相加。
  该阶段计入 norm_ns，跨版本比较合计 norm_ns 与 residual_ns。
- Decode 在首层为每个输入行生成一次分半旋转的正余弦值。当前步的所有层、查询头及
  KV 头共享同一行的值，下一步重新填充，避免重试和调度换序后沿用错误位置。
  暂存空间为 B × head_dim 个 FP32 值，容量随工作区复用。Prefill 沿用原 RoPE。
  原生 GCC 路径显式按原有乘加顺序融合，先舍入正弦乘积，再计算余弦乘加。
- 当 Attention 只用调用线程时，先消费当前请求的页段，再写入下一行。
  直接使用已有的分数缓冲区，省去页段快照与并行分片工作区分配。并行执行仍遵循
  [P11.6.4 的只读快照和批量事务约束](../cpu-batch-attention/README.md)。

## 数值与回归

基线为 `6d377c4`。旧版仅加入 `decode_profile.cpp` 的二进制输出功能，链接未修改的
P11.6.4 计算库。Windows MSVC Release 和 WSL Ubuntu 22.04 原生 GCC 各自与本平台基线比较。
SmolLM2-135M-Instruct 使用预交错 W8A8 G64。对 B=1、2、4、8、16 分别开启和关闭联合投影，
每组输入 16 Token 后对照 10 次固定 Token 的 Decode。每个平台共 620 行 × 49,152 个
FP32 logits，共 121,896,960 字节。计时只统计热身后的步骤，二进制对照包含所有步骤。

另在两个平台运行 `miniprefix_quantized_compare sweep`。每个平台均验证 540 行全词表 logits，
覆盖 Dense、分页、非整页共享、跨页追加、COW 和变长批次。
Windows 全量 CTest 64/64、Linux 核心 CTest 9/9、Python 单元测试 35/35。
新算子测试覆盖奇数尾部、SIMD 边界、宽行、原地别名、部分重叠、空批量、极端值和非法参数。

## 性能口径

Windows i9-13980HX，四线程，掩码 `0x55`。分层剖析使用 Dense Decoder，
按联合投影模式逐步累加各阶段耗时，取 8 个有效步的中位数。剖析程序逐版本顺序执行，
受频率和系统负载影响。二进制输出在 Decode 计时范围外。

Worker 采用分页 KV，每页 16 Token，禁用前缀缓存。旧版和新版常驻并按轮交换测量次序。
[短提示](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decoder-ops/short.csv) 测 6 轮，每轮输入 16 Token、Decode 24 步。
[长提示](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decoder-ops/long.csv) 测 3 轮，每轮输入 256 Token、Decode 40 步。长提示按语料顺序拼接，
保留各请求原来的起点。固定并发，所有请求同一轮提交，提示在一个 Engine step 内完成。
TTFT 从首个请求开始提交至收到各自首个 Token，按请求取中位数。吞吐与 TPOT 先按轮计算再取中位数。
P95/P99 基于关闭剖析后的所有纯 Decode 步时长，用最近秩法计算。每个版本每组只有
144 或 120 个 Decode 步，P99 仅供排查波动，不能代表持续到达时的排队尾延迟。

## 算子耗时

[逐步数据](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-decoder-ops/stages.csv) 汇总全部 30 层与层外开销。单位 ms，箭头左侧为 P11.6.4，右侧为 P11.6.5。

| B | SwiGLU | Norm + Residual | RoPE | Attention |
|---:|---:|---:|---:|---:|
| 1 | 0.514 → 0.156 | 0.432 → 0.135 | 0.136 → 0.007 | 0.323 → 0.266 |
| 2 | 0.950 → 0.389 | 0.500 → 0.213 | 0.303 → 0.104 | 0.565 → 0.610 |
| 4 | 1.843 → 0.694 | 0.826 → 0.280 | 0.616 → 0.192 | 1.196 → 1.169 |
| 8 | 3.885 → 1.392 | 1.627 → 0.444 | 1.326 → 0.417 | 1.811 → 1.961 |
| 16 | 7.915 → 3.048 | 3.235 → 0.814 | 2.747 → 0.862 | 3.595 → 3.532 |

## Worker 结果

吞吐单位为 tok/s，其余时间为 ms。共 39 组配对，生成 Token 全部相同，无批量回退。
两平台的 620 行跨版本二进制对照均逐字节一致。

| 提示长度 | B | TTFT | 吞吐 | TPOT | 步耗时 P95 | 步耗时 P99 | 吞吐变化 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 34.10 → 25.26 | 98.40 → 103.43 | 10.16 → 9.67 | 14.69 → 13.67 | 20.94 → 17.84 | +5.1% |
| 16 | 2 | 67.56 → 49.93 | 147.01 → 167.00 | 13.61 → 11.98 | 17.37 → 16.60 | 24.07 → 21.47 | +13.6% |
| 16 | 4 | 137.46 → 99.43 | 208.54 → 242.61 | 19.18 → 16.49 | 26.80 → 21.23 | 31.12 → 26.83 | +16.3% |
| 16 | 8 | 267.25 → 218.42 | 357.23 → 458.15 | 22.39 → 17.46 | 33.10 → 23.13 | 40.59 → 28.04 | +28.2% |
| 16 | 16 | 547.91 → 419.62 | 449.52 → 601.28 | 35.66 → 26.61 | 43.73 → 31.83 | 47.19 → 38.61 | +33.8% |
| 256 | 1 | 848.61 → 740.21 | 76.35 → 80.54 | 13.10 → 12.42 | 20.30 → 16.60 | 23.79 → 20.87 | +5.5% |
| 256 | 4 | 3321.65 → 2843.11 | 164.21 → 174.02 | 24.36 → 22.99 | 34.47 → 29.58 | 39.81 → 41.69 | +6.0% |
| 256 | 8 | 6874.21 → 5575.98 | 211.51 → 266.82 | 37.82 → 29.98 | 44.37 → 62.92 | 49.46 → 89.00 | +26.1% |

256 Token、B=8 的新版三轮平均步耗时分别为 28.97、29.98、46.33 ms。
第三轮最初连续 10 步超过 55 ms，最大 117.35 ms。旧版该组没有超过 55 ms 的步。
保留所有样本。中位数提升与尾部回退同时存在，尚无证据将慢步归因于特定算子或线程调度。
B=4 长提示的 P99 也有小幅上升。后续应增加配对轮数，并同步采集线程唤醒和 CPU 频率。

## 复现

按 [P11.6.4](../cpu-batch-attention/README.md) 准备构建环境和模型。先在 `6d377c4` 上
仅应用本阶段 `miniprefix/benchmarks/decode_profile.cpp` 的输出改动，构建并保存
`miniprefix_worker.exe`、`miniprefix_decode_profile.exe` 为构建目录内的
`p1164-worker.exe`、`old65.exe`。切换到新版本后重新编译。亲和性掩码应适配本机。

```powershell
cmake --build build-decode-native --clean-first --target miniprefix_decode_profile miniprefix_worker miniprefix_quantized_compare
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/old65.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','build-decode-native/ref65.bin'],stdout=open('build-decode-native/ref65.csv','w')); pin(p,0x55);exit(p.wait())"
if($LASTEXITCODE){exit 1}
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_decode_profile.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt','build-decode-native/new65.bin'],stdout=open('build-decode-native/new65.csv','w')); pin(p,0x55);exit(p.wait())"
if($LASTEXITCODE){exit 1}
python -c "from pathlib import Path; a,b=[Path('build-decode-native/'+k+'65.bin').read_bytes() for k in ['ref','new']];print(len(a),len(b));assert a==b"
if($LASTEXITCODE){exit 1}
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1164-worker.exe build-decode-native/miniprefix/miniprefix_worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-decode-native/runs65.csv --weight-bytes 142884864 --reference-name P11.6.4 --worker-name P11.6.5 --trials 6 --steps 24
if($LASTEXITCODE){exit 1}
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1164-worker.exe build-decode-native/miniprefix/miniprefix_worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf build-decode-native/long65.csv --weight-bytes 142884864 --reference-name P11.6.4 --worker-name P11.6.5 --trials 3 --steps 40 --prompt 256 --sizes 1 4 8
```

输出文件为原生 FP32，顺序为批量大小、联合派发开关（先开后关）、步、请求行、词表索引。
每次比较应在同一平台和相同浮点编译设置下运行。
