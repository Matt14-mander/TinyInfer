# CPU 量化推理使用指南

TinyInfer 的 CPU Decoder 可以独立运行 Llama 类增量推理。[五精度验收](benchmarks/cpu-acceptance/README.md)
使用 SmolLM2-135M-Instruct。MiniPrefix 保留 FP32 参考路径，并提供可选的 [W8A8 Runner](benchmarks/quantized-runner/README.md)。

## 构建与模型

从仓库根目录运行。Windows 使用已初始化的 MSVC 开发者终端，Linux 可用 GCC。
以下以单配置 Ninja 为例。原生指令集构建用于本机，分发到其他硬件时关闭 native 并重新编译。

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_ENABLE_NATIVE_ARCH=ON -DTINYINFER_BUILD_BENCHMARKS=ON -DTINYINFER_BUILD_EXAMPLES=ON -DTINYINFER_BUILD_TESTS=ON
cmake --build build-cpu --target tinyinfer_mpfx_quantize tinyinfer_int4_bench tinyinfer_mpfx_decoder_tests tinyinfer_incremental_decode_tests
ctest --test-dir build-cpu -R "mpfx_decoder|incremental_decode" --output-on-failure
```

按 [MiniPrefix 真模型准备步骤](../miniprefix/docs/real_model.md) 安装 Python 依赖，
使用 revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`。若已有对应
`model.mpf`、`tokenizer.json` 和 `config.json`，可直接使用。

```sh
python miniprefix/tools/prepare_model.py --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --output build-miniprefix-models/smollm2-135m-instruct
```

## 在线打包与离线部署

以下为 C++ 调用片段。包含 `tinyinfer/backend/cpu/mpfx_decoder.h`，链接
`TinyInfer::tinyinfer`。将 `source` 设为原始 model.mpf 路径。每次选择一种方案。

|模式|构建 DecoderPlan 的方式|
|---|---|
|FP32|用 WeightLayout::Panel64 加载 FP32 源|
|W8A32|用 WeightLayout::Int8Panel64 和 {64, false} 加载，保留默认 FP32 激活|
|W8A8|与 W8A32 相同，创建上下文或复制计划之前调用 plan.preinterleave_w8a8()|
|W4A8|用 WeightLayout::Int4K4 和 {64, false} 加载，自动使用 INT8 激活|
|混合|Int4K4 加载时传入方案中的 quantization 与 overrides，或映射已转换的分段文件|

```cpp
using namespace tinyinfer::cpu;
auto model = load_mpfx_decoder(source, 256, WeightLayout::Int8Panel64, {64, false});
model.plan.preinterleave_w8a8();
auto pool = std::make_shared<ThreadPool>(4);
auto ctx = model.plan.create_context();
ctx.set_thread_pool(pool);
ctx.enable_joint_decode();
auto first = ctx.prefill({100, 200, 300});
auto next = ctx.decode(400);
ctx.reset();
```

示例 token ID 用于说明调用顺序。实际应用用模型的 tokenizer 和聊天模板编码；
prefill 只返回最后位置的词表 logits。每次从 logits 选一个 ID，遇到 EOS 即停止，
否则将该 ID 传给 decode。上限以 `model.plan.context_limit()` 为准。
上下文创建时分配完整的连续 FP32 KV，`model.plan.dense_kv_bytes()` 仅统计 K/V。
reset 清除已提交长度并复用内存。每条活跃序列独占一个上下文，计划和线程池可以共享。

## 多 Token 追加

使用统一的 append 接口可以在已有历史上继续 Prefill。例子中的 ctx 从空上下文开始。

```cpp
using namespace tinyinfer::cpu;
DecodeProfile profile;
auto first_chunk = ctx.append({100, 200});
auto suffix = ctx.append({300, 400, 500}, &profile);
auto last_prompt = ctx.append({600}, AppendMode::Prefill);
auto next_step = ctx.append({700});
```

自动模式在已有历史且只追加一个 Token 时选择 Decode，其余非空输入选择 Prefill。
调度器已知阶段时可显式传 AppendMode::Prefill 或 AppendMode::Decode，
后者要求已有历史且仅一个 Token。原 prefill 仍只允许空上下文，decode 仍要求已有历史。
每次返回最后位置的独立 logits。一次调用可跨多个内部块，失败后该调用整体不提交，
已有历史和调用方传入的 profile 不变。[回滚语义与逐位置验证](benchmarks/cpu-append/README.md)。

## 离线映射

以下命令生成可直接映射的混合权重，输出必须是新文件。Windows 可在可执行文件名后补 .exe。

```sh
build-cpu/examples/tinyinfer_mpfx_quantize build-miniprefix-models/smollm2-135m-instruct/model.mpf build-cpu/mixed.mpfq --segmented-plan docs/benchmarks/int4-objective/mix_mid.plan
```

```cpp
using namespace tinyinfer::cpu;
auto model = map_segmented_mpfx("build-cpu/mixed.mpfq", 256, WeightLoading::AsyncFixed);
auto ctx = model.plan.create_context();
```

MPFQ0004 用 map_segmented_mpfx。需要启动时完整校验可用 Eager。
AsyncFixed 在使用前校验对应段，首次使用可能抛错。映射存续期间保持源文件不可变。
旧版 MPFQ0003 的映射入口是 map_mpfx_decoder。不要仅凭文件扩展名选择加载路径。

可选调度器必须与上下文绑定同一线程池。P10.7.2.1 Measured 是默认调度算法，
需要显式调用 set_projection_scheduler 才会生效。P10.7.3 Stable 为实验选项，
参见[分平台验收](benchmarks/int4-stable/README.md)。更换线程池将清除自动决策。

## 验收与回放

请先按[归档说明](benchmarks/README.md#archived-measurements)恢复 CPU 基准所需的输入和历史数据。

```sh
python -B benchmarks/cpu_acceptance.py build-miniprefix-models/smollm2-135m-instruct build-cpu/acceptance --bench build-cpu/benchmarks/tinyinfer_int4_bench
python -B benchmarks/cpu_acceptance.py build-miniprefix-models/smollm2-135m-instruct build-cpu/acceptance
python -B -m unittest discover -s benchmarks -p "test_cpu_acceptance.py"
```

第一条命令会在指定目录写入五组新测量。热推理阶段五份模型同时驻留，请预留数 GiB 内存。
第二条使用本地 tokenizer 离线重算汇总。第三条仅回放归档数据，无需模型。
原始耗时见 time.csv，逐步误差见 errors.csv，生成文本见 answers.json。
