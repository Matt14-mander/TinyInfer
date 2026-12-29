# P11.6.4 · W8A8 跨请求 Attention 与 GQA 查询头并行

## 执行顺序与事务边界

复用 [P11.6.3 的批量投影和线程池](../cpu-decode-profile/README.md)。
单请求和多请求共享 Decode 实现，按层完成下列工作。

1. 保持 Runner 的批量预约、调度顺序和部分尾页 COW。执行 QKV 投影后，在提交线程上按请求写入
   新 KV 并应用各自绝对位置的 RoPE。先检查每段指针和有效行数，再复制页段描述。
   分页池会复用描述数组，工作线程只读取本批次保留的描述副本及其指向的 KV 数据。
2. 将任务编号映射到请求和完整 Query Head。每个查询头通过整数除法找到对应 KV Head。
   多个查询头可读同一 KV Head。任务按编号循环分给线程，每个任务独占输出中的一段。
   短历史留在调用线程。当全部请求可见 Token 数之和乘查询头数达到 512 时，
   每 256 个头与 Token 的组合分配一个执行分片，受线程池大小、任务数、8 线程上限约束。
3. 每个分片独占一行 FP32 分数，长度按当前最长历史向上取整到 64 的倍数。
   在原缓冲区内按顺序求最大值、指数和归一化。每个头覆盖全部可见页，保持点积与
   Value 累加的先后次序。临时空间只含分数和页段描述，不复制历史 KV。
4. 线程池同步返回后再执行 O 投影。工作线程不访问 KVManager，不负责发布和回滚。
   任意异常沿原有事务路径处理，整批 logits 校验通过才提交。
   `DecodeProfile::attention_threads` 为请求的最大分片数。并行时 `softmax_ns` 按层取各分片
   Softmax 累计耗时中的最大值，不能当作所有线程的总 CPU 时间。

Dense 和原生分段分页后端显式声明 KV 数据在同一层其他请求写入期间仍然有效。
Gather 复用可变的历史数据缓冲区，保持串行。自定义存储默认串行。
无多线程池、非 W8A8 和 Prefill 沿用原有计算路径。可在创建上下文后调用
`enable_parallel_attention(false)` 进行串行对照，同一批的开关必须一致。

## 测量方法

Windows，i9-13980HX，MSVC Release，线程池大小 4，亲和性掩码 `0x55`。
SmolLM2-135M-Instruct，W8A8 G64，分页 KV 每页 16 Token，关闭前缀缓存以隔离计算收益。

- [Decoder 配对记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batch-attention/attention.csv) 在同一进程中运行两套独立分页池，使用同一个模型和
  ProjectionScheduler。按步交换串行与新路径的执行顺序。每个批量在同一条真实文本序列上
  增量 Prefill 至 16、128、512 Token 历史，分别追加 16 步固定 Token。各请求起点错开。
  计时边界为 DecodeBatchWorkspace::decode，不含批量页预约、Prefill、采样和通信。
  以完整词表 FP32 logits 逐字节对比，每步一致才输出记录。
- 每组第 0 步用于预热。第 3、6、9、12、15 步记录 30 层 Attention 时间之和，
  含段描述处理、派发和等待。剩下 10 步关闭探针，取每步耗时中位数作为 TPOT，
  整批吞吐为 B 除以该时间。线程列为开启探针后各测量步的最小到最大分片数。
  记录中未启用剖析时，Attention 与线程字段填零。
- [Worker 配对记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batch-attention/workers.csv) 使用独立的原版 `c05a9ab` 和本阶段 Worker。
  两个进程常驻并交替测量，每种批量预热后测 4 轮，每轮 16 Token 提示、16 步 Decode。
  计入 Worker 通信、采样和事件返回，检查实际批量、回退、生成 ID 与资源释放。
  这组结果只代表固定并发下的短提示负载。

## Decoder 对照

串行列通过同一二进制的 `enable_parallel_attention(false)` 使用原有逐行计算。
新路径同时启用分片调度和单行原地 Softmax，表中收益包含两部分。时间单位 ms，
吞吐单位 tok/s。历史长度指首步之前已提交的 Token 数，之后每步增加 1。

| 历史 | B | 线程 | 串行 Attention | 新 Attention | 串行吞吐 | 新吞吐 | 串行 TPOT | 新 TPOT | 吞吐变化 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 1-1 | 0.66 | 0.37 | 86.6 | 85.5 | 11.55 | 11.70 | -1.3% |
| 16 | 2 | 1-2 | 1.10 | 0.64 | 172.0 | 176.2 | 11.63 | 11.35 | +2.4% |
| 16 | 4 | 2-4 | 2.06 | 1.17 | 291.4 | 302.8 | 13.73 | 13.21 | +3.9% |
| 16 | 8 | 4-4 | 4.38 | 1.66 | 405.0 | 444.0 | 19.75 | 18.02 | +9.6% |
| 16 | 16 | 4-4 | 7.79 | 2.83 | 458.4 | 540.2 | 34.91 | 29.62 | +17.8% |
| 128 | 1 | 4-4 | 2.64 | 2.80 | 71.3 | 72.5 | 14.02 | 13.79 | +1.6% |
| 128 | 2 | 4-4 | 3.83 | 1.99 | 151.3 | 174.2 | 13.22 | 11.48 | +15.1% |
| 128 | 4 | 4-4 | 7.86 | 3.40 | 188.7 | 252.1 | 21.19 | 15.87 | +33.5% |
| 128 | 8 | 4-4 | 13.47 | 5.61 | 264.1 | 361.6 | 30.29 | 22.12 | +36.9% |
| 128 | 16 | 4-4 | 28.05 | 11.67 | 295.6 | 422.9 | 54.13 | 37.84 | +43.1% |
| 512 | 1 | 4-4 | 6.41 | 3.83 | 63.3 | 77.9 | 15.79 | 12.83 | +23.0% |
| 512 | 2 | 4-4 | 12.24 | 6.08 | 93.3 | 129.5 | 21.44 | 15.45 | +38.8% |
| 512 | 4 | 4-4 | 25.43 | 11.95 | 100.9 | 155.4 | 39.65 | 25.74 | +54.0% |
| 512 | 8 | 4-4 | 52.29 | 21.74 | 113.1 | 199.1 | 70.71 | 40.19 | +76.0% |
| 512 | 16 | 4-4 | 101.62 | 41.40 | 124.5 | 221.6 | 128.55 | 72.20 | +78.0% |

共核对 15 组、240 对 Decode 调用、1,488 行全词表 logits，包含预热步。
512 Token 历史、B=16 时，Attention 中位数下降 59.3%，TPOT 下降 43.8%。
相同历史下 B=1 也有 23.0% 的吞吐提升，说明单请求可以利用 GQA 查询头并行。
短历史的结果更易受派发和系统负载影响。128 Token 历史、B=1 的 Attention 从
2.64 增至 2.80 ms。16 Token 历史、B=1 保持单线程，整体吞吐下降 1.3%。

## Worker 对照

表中吞吐和 TPOT 分别按 4 轮取中位数。最后一列记录新版同轮吞吐更高的次数。

| B | P11.6.3 tok/s | P11.6.4 tok/s | P11.6.3 TPOT ms | P11.6.4 TPOT ms | 吞吐变化 | 胜出 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113.71 | 110.06 | 8.79 | 9.09 | -3.2% | 1/4 |
| 2 | 162.67 | 171.50 | 12.30 | 11.67 | +5.4% | 3/4 |
| 4 | 233.64 | 235.30 | 17.12 | 17.01 | +0.7% | 1/4 |
| 8 | 396.25 | 437.18 | 20.19 | 18.30 | +10.3% | 4/4 |
| 16 | 459.10 | 520.47 | 34.85 | 30.74 | +13.4% | 4/4 |

20 组配对均生成相同 Token，未发生批量回退。B=8、16 各轮均有提升。
B=1 有小幅回退，B=4 仅一轮胜出，不能认为小批量已有稳定收益。
未对长历史做 Worker 通信和排队测量，也未测持续到达的 P95/P99。

## 回归与复现

Windows Release CTest 64/64，WSL Ubuntu 22.04 核心 CTest 8/8，Python 35/35。
Windows 和 WSL 分别运行 `miniprefix_quantized_compare sweep`。各自对照 540 行
49,152 维 logits，逐字节一致。[逐位置结果](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-batched-decode/positions.csv)与之前相同。
新增回归覆盖 255 Token 共享前缀、两行部分页 COW 后工作区扩容失败、重试、头并行、
乱序输入、不同长度和页偏移、工作区复用、Gather 串行回退及最终清理。
不同平台分别与其本地参考执行对照，未做跨平台浮点字节相等的假设。

按 [P11.6.2](../cpu-batched-decode/README.md) 准备模型和基准构建。先保存
`c05a9ab` 的 Worker 到 `build-decode-native/p1163-worker.exe`。切换到新代码后完整重编。
在项目根目录执行以下 PowerShell 命令，其他机器需要确认核心掩码。

```powershell
cmake --build build-decode-native --clean-first --target miniprefix_batch_attention miniprefix_worker miniprefix_quantized_compare
$model = "build-miniprefix-models/smollm2-135m-instruct/model.mpf"
./build-decode-native/miniprefix/miniprefix_quantized_compare.exe $model docs/benchmarks/int4-objective/samples.txt sweep | Set-Content positions.csv -Encoding ascii
if ($LASTEXITCODE) { throw "logits mismatch" }
python -c "import subprocess as s; from miniprefix.benchmarks.dense_recheck import pin; p=s.Popen(['build-decode-native/miniprefix/miniprefix_batch_attention.exe','build-miniprefix-models/smollm2-135m-instruct/model.mpf','docs/benchmarks/int4-objective/samples.txt'],stdout=open('attention.csv','w')); pin(p,0x55);exit(p.wait())"
if ($LASTEXITCODE) { throw "attention comparison failed" }
python -m miniprefix.benchmarks.cpu_batched_decode build-decode-native/p1163-worker.exe build-decode-native/miniprefix/miniprefix_worker.exe build-miniprefix-models/smollm2-135m-instruct/model.mpf workers.csv --weight-bytes 142884864 --reference-name P11.6.3 --worker-name P11.6.4 --trials 4 --steps 16
```
