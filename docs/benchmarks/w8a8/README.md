# P10.4 · CPU 动态激活量化

W8A8 是按上下文启用的标量参考路径。使用已有 INT8 权重，默认仍为 W8A32。在线量化 MPFX 与离线 MPFQ 共用同一套执行逻辑，无需重新导出模型。

```cpp
using namespace tinyinfer::cpu;
auto model = load_mpfx_decoder("model-g128.mpfq", 256);
auto ctx = model.plan.create_context();
ctx.enable_w8a8();
DecodeProfile profile;
auto logits = ctx.prefill({1, 123, 567}, &profile);
auto next = ctx.decode(42);
ctx.reset();
ctx.enable_w8a8(false);
```

## 计算与生命周期

- 每行对应一个 token。沿 K 按权重组大小 G（32、64、128）分组，每组动态计算 FP32 缩放系数 sx = max(abs(x))/127。全零组取 1，极小非零组下限为最小正 FP32 次正规数。输入必须有限。按最近整数舍入，半整数向远离零方向取整，限幅至 [-127,127]。
- 每组先做有符号 INT8 点积，INT32 局部和绝对值至多 128 × 127² = 2,064,512。转为 FP32 后乘以该组激活和权重缩放系数的乘积，再按 K 顺序累加。尾组和尾面板不填充。保留按列并行，不使用手写 SIMD 整数点积。
- 每层每个 chunk 量化四次，分别供 Q/K/V、O、Up/Gate、Down 投影使用。INT8 LM Head 每次调用再量化末行一次，混合 FP32 头跳过。DecodeProfile 的 activation_quantizations 可验证次数，量化耗时计入对应投影。注意力、归一化、KV 和 logits 仍为 FP32。
- 仅允许在空上下文切换模式，防止混用已有 KV。启用时按上下文分配工作区，reset 保留，关闭时释放。令 M 为最大分块行数，D 为隐藏维度和 FFN 中间维度的较大值，额外张量有效载荷为 M × (D + 4 × ceil(D/G)) 字节。此模型 M=32、D=1536、G=128，共 50,688 字节。线程各自使用至多 64 个 INT32 局部和。

## SmolLM2-135M-Instruct

沿用 [P10.1 冻结样本](../int8-quality/samples.txt) 和评价口径。Windows MSVC Release AVX2，单线程不绑核，两个量化配置共享 G128 INT8 头的同一份权重。英文、中文和 Python 共 413 个预测位置。时间为预热一轮后轮换顺序的六轮中位数，Prefill 32 个 token，Decode 每轮取 8 步均值，排除建模及创建上下文。只比较本轮结果。

| 配置 | 困惑度 | 与 FP32 首选一致 | Prefill ms | Decode ms/步 |
|---|---:|---:|---:|---:|
| FP32 | 62.732 | 413/413 | 481.74 | 93.73 |
| W8A32 | 62.592 | 385/413 | 409.12 | 37.55 |
| W8A8 | 62.675 | 370/413 | 747.41 | 40.33 |

W8A8 相比 W8A32 多消耗约 83% 的 Prefill 时间和 7% 的 Decode 时间。标量实现用于验证后续整数内核，目前没有性能优势。五道贪心生成题中四道输出文字一致，减法题措辞改变，三个版本均未在限制内给出正确答案。样本规模不足以判断通用质量。

[原始记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a8/raw.txt) · [分项汇总](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a8/summary.csv) · [生成文本](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/w8a8/answers.json)

## 复现

```powershell
cmake --build build-decode-native --target tinyinfer_quality_bench
$model='build-miniprefix-models/smollm2-135m-instruct'
$bench='./build-decode-native/benchmarks/tinyinfer_quality_bench.exe'
& $bench "$model/model.mpf" docs/benchmarks/int8-quality/samples.txt --w8a8
```

使用本机分词器重新生成样本及汇总时，运行以下命令。脚本读取当前仓库文本，若文档已修改则可能与冻结样本不同。

```powershell
./build-miniprefix-env/Scripts/python.exe benchmarks/quality.py $model $bench build-decode-native/p104 --w8a8
```
