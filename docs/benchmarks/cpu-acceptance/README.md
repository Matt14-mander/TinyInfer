# P10.7.4 · CPU 量化推理验收与 P11 接口审查

[运行指南](../../cpu-quantized-inference.md) · [完整指标](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-acceptance/summary.csv) · [逐步时间](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-acceptance/time.csv) · [逐位置误差](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-acceptance/errors.csv) · [加载与内存](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-acceptance/memory.csv) · [生成回答](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/cpu-acceptance/answers.json)

## 验收口径

基于 0ec6239。Windows、i9-13980HX、MSVC Release native，整数路径使用 AVX-VNNI。
同一 SmolLM2-135M-Instruct MPFX0001 源，revision 12fd25f77366fa6b3b4b768ec3050bf629380bac。
所有量化模式使用 G64。FP32 用 Panel64，W8A32 保持浮点激活，W8A8 在创建上下文前预交错。
W4A8 全投影含 LM Head 均为 INT4。mixed 使用 [mix_mid.plan](../int4-objective/mix_mid.plan)，
恢复 72 个层内投影和 LM Head 至 INT8。所有模式均保留 FP32 embedding、norm 和 KV。

使用同一个 4 线程 Fixed 池，不绑核，关闭自动调度，整数激活路径使用联合 Decode。
统一预算便于比较精度模式；此处未为每种模式单独寻优。性能数字不与 P10.7.3 的
16 线程 Hybrid 或 mmap 结果直接比较。Linux 仅跑相关 C++ 回归，未重复本表性能测试。

## 热推理

固定[语料](../int4-objective/samples.txt)的 15 篇文本，按篇轮换五种模式，每种模式在每个位置出现三次。
同进程持有五份模型，首次计时前各预热一次 Prefill 和 Decode。每篇重置上下文，
输入 32 Token 后按真实文本追加 64 步。每种模式独立统计 15 次 Prefill、960 次 Decode。
Prefill 列为返回首个 logits 的中位耗时，不含分词、采样、排队、模型加载。
TPOT 为逐步平均耗时，吞吐为实际 Token 数除以总耗时，P95/P99 采用最近秩。

|模式|Prefill ms|Prefill tok/s|TPOT ms|Decode tok/s|P95 ms|P99 ms|
|---|---:|---:|---:|---:|---:|---:|
|FP32|131.29|238.61|37.53|26.64|53.19|62.83|
|W8A32|130.15|241.76|16.48|60.67|24.04|27.08|
|W8A8|97.36|336.10|14.96|66.83|21.45|24.15|
|W4A8|92.19|339.20|10.59|94.41|15.81|18.00|
|混合|90.53|344.30|12.36|80.89|18.04|20.11|

## 加载与内存

每个模式独立进程在线打包一次。加载包含读取和布局转换，首次推理为构建上下文后
32 Token Prefill 加 greedy 选取。峰值为首次推理结束时 Windows 累积峰值工作集，
包含转换临时分配。模型有效载荷为打包投影加 FP32 embedding 和 norm，包含单独打包的
共享输出头。KV 每个 256 Token 上下文另占 11.25 MiB，未计入模型载荷。
未清文件缓存，加载耗时仅为单次观察，不能视作冷启动分布或离线部署占用。

|模式|投影 MiB|模型 MiB|峰值工作集 MiB|加载 ms|首次推理 ms|
|---|---:|---:|---:|---:|---:|
|FP32|513.00|621.13|1140.36|3702.47|111.16|
|W8A32|136.27|244.40|762.18|2929.95|142.18|
|W8A8|136.27|244.40|762.19|2532.79|81.76|
|W4A8|72.14|180.27|698.89|1964.04|72.79|
|混合|93.66|201.79|720.45|1925.64|99.97|

## 数值与生成

每种模式对照 FP32 的 975 个位置（15 个 Prefill 末位和 960 步 Decode），每位置 49,152 维。
MAE 和全局 RMSE 按所有元素统计，余弦按位置平均。另从每篇首 Token 开始逐步打分，
PPL 为全部 1,801 个真实目标的平均 NLL 取指数。Top-1 为这些位置和 FP32 预测相同的比例。

|模式|MAE|RMSE|最大绝对误差|余弦|Top-1 一致|PPL|
|---|---:|---:|---:|---:|---:|---:|
|FP32|0|0|0|1|100%|15.770|
|W8A32|0.141|0.179|1.382|0.99960|96.61%|15.819|
|W8A8|0.285|0.362|2.788|0.99835|93.67%|15.968|
|W4A8|2.868|3.739|29.903|0.88052|57.69%|25.766|
|混合|1.460|2.025|20.303|0.95349|74.35%|18.204|

[27 个对话](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/int4-objective/inputs.json)独立 greedy 生成，遇 EOS 或达到 32 Token 停止。
重复率为每条回答内部重复的四元 token 组数之和除以总组数，排除 EOS。每个模式的子目录
保存 chat.csv 原始生成 ID 和 loss.csv 逐目标损失。

|模式|EOS 结束|与 FP32 文本完全相同|重复率|
|---|---:|---:|---:|
|FP32|21/27|27/27|0.28%|
|W8A32|21/27|20/27|0.27%|
|W8A8|23/27|18/27|0.28%|
|W4A8|5/27|0/27|26.06%|
|混合|21/27|4/27|2.30%|

沿用原严格短答评分，五种模式均为 0/22。例题要求仅输出 Paris，FP32 给出完整句子，
仍会判错。该分数缺乏区分度。与 FP32 相同也不保证正确，例如参考模型把通常会吠叫的动物答成猫。
样本量较小，不能代替通用知识评测。优先用 W8A8 验证 P11 质量和性能，保留 W8A32 作高保真对照。
混合精度比 W8A8 快约 21%，但 PPL 增加约 14%。纯 W4A8 仅保留为压缩与吞吐对照。

## 代码审查和 P11 接入边界

1. **上下文与准入，已补齐查询。** [DecoderPlan](../../../include/tinyinfer/backend/cpu/incremental_decode.h)
   的 context_limit() 反映实际容量。检查点 config.context 可能更大。dense_kv_bytes() 在创建上下文前
   按层数、容量、KV 头宽度和 FP32 K/V 计算并检查溢出。已验证缩短容量的 INT8 和映射 GQA 模型。
   该值不含 workspace、logits 和分配器开销，不能用作整个请求的内存预算。
2. **共享与生命周期。** [执行实现](../../../src/backend/cpu/incremental_decode.cpp)要求预交错在共享前完成。
   上下文持有共享权重，独占 KV、长度和 scratch。线程池提交串行化。映射文件必须保持不变。
   不要让两个请求同时写同一上下文。reset 仅清长度，取消后需释放上下文或回收到有界池。
3. **追加与回滚，P11 首要阻塞项。** [ModelRunner](../../../miniprefix/include/miniprefix/model.h)
   的 append 可在已有历史上追加多个 Token。当前 prefill 要求空上下文，decode 仅接收一个 Token。
   不宜用循环 decode 模拟事务，后续步骤失败会留下已提交的部分历史。新增分块追加时需将
   Prefill/Decode 标志与 length_ 解耦，验证输入范围、失败不提交、重试结果以及请求间隔离。
4. **分页与共享。** 当前每个上下文预分配连续 KV，无法直接兑现 MiniPrefix 的页预约、fork、
   部分页 COW 和 prefix lease。建议先在独立开关下接顺序执行的量化 Runner，保留原 CPU 参考，
   禁止声明未实现的共享和批量能力。随后让注意力通过现有 KVManager 的页表读取已提交历史，
   统一处理预约、发布和释放，避免同时维护两套 KV。批量失败时要验证所有请求同时回滚。
5. **性能证据。** 上一阶段的 [Stable](../int4-stable/README.md) 仍为显式选项。
   本次回归验证精度路径、样本完整性、位置、时间、参考 logits 及生成顺序。性能记录为
   单机基线，不在 CI 中设置依赖本机负载的绝对延迟门限。

本轮 Windows CTest 63/63，Linux WSL2 解码相关 2/2，Python benchmark 测试 38/38。
没有变更 MiniPrefix 的服务协议、调度或 CUDA 实现。
