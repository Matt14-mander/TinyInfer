# Qwen2.5-1.5B-Instruct

MiniPrefix 可直接运行 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)。分词和对话模板来自模型目录，C++ Worker 负责推理、采样和调度。CUDA 三种精度共用一份原生模型文件。

## 导出与生成

在仓库根目录执行。示例使用 Windows 开发者终端、PowerShell、Ninja、CUDA Toolkit 12.5 和计算能力 8.9 的 GPU。请按设备调整架构号。构建和推理均可离线运行，首次安装依赖和下载模型需要联网。

```powershell
cmake -S . -B build-mixed -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_MINIPREFIX=ON -DTINYINFER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-mixed --target miniprefix_cuda_worker --parallel 4
python -m venv build-miniprefix-env
$py = 'build-miniprefix-env/Scripts/python.exe'
& $py -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r miniprefix/tools/requirements-reference.txt -r miniprefix/apps/requirements-serve.txt
$env:HF_HOME = "$PWD/build-miniprefix-models/hf-cache"
$model = 'build-miniprefix-models/qwen2.5-1.5b-instruct'
$worker = 'build-mixed/miniprefix/miniprefix_cuda_worker.exe'
& $py -m miniprefix.tools.prepare_model --model-id Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --output $model
& $py -m miniprefix.apps.generate --worker $worker --model-dir $model --backend cuda-fp16 --cuda-graphs --context 128 --kv-blocks 16 --prompt "请用一句话回答，中国的首都是哪里？" --max-new-tokens 24 --json
```

原始 BF16 文件约 3.09 GB，导出的 FP32 文件约 6.17 GB。已有完整快照时可在导出命令后加 `--local-only`，使用同一版本的配置、分词器、生成配置与单个 safetensors 文件。工具在 `manifest.json` 中记录版本与 SHA-256。本次核对的两个文件如下。

| 文件 | SHA-256 |
| --- | --- |
| `model.safetensors` | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |
| `model.mpf` | `ab82bfac01d656a7fc51837e38fe4a452d42dd32e3b7536539cc7e4a304938c2` |

本机 FP16 贪心输出为“中国的首都是北京。”，随后遇到 EOS 151645。切换到 `cuda` 或 `cuda-bf16` 可以复用相同的模型目录。运行 BF16 需要计算能力 8.0 或更高。

## HTTP 与流式输出

沿用上面的变量，启动[本地服务](../apps/README.md#http-服务)。结束服务后再跑基准，确保同一时间只有一个 Worker 占用显存。

```powershell
& $py -m miniprefix.apps.serve --worker $worker --model-dir $model --served-model-name qwen --backend cuda-fp16 --cuda-graphs --context 128 --kv-blocks 32 --prefix-cache-blocks 8
```

从另一个终端调用，设置 `temperature=0` 以复现贪心输出。

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen","messages":[{"role":"user","content":"请用一句话回答，中国的首都是哪里？"}],"max_tokens":24,"temperature":0,"stream":true}'
```

本机通过 HTTP 回环测试了流式和非流式请求。两次文本一致，均以 `stop` 结束，SSE 最后收到 `[DONE]`。第二次复用了 39 个提示 token 中的 38 个，最后一个重新计算 logits。

## 模型实现与边界

- [官方配置](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json)包含 28 层、隐藏维度 1536、FFN 维度 8960、12 个查询头和 2 个 KV 头，头维度 128，词表大小 151936。当前适配全注意力、未缩放的 split-half RoPE 和 SiLU。模型标称上下文为 32768，本页性能测试只使用 128。
- [导出工具](../tools/prepare_model.py)用 `MPFX0002` 保存每层 Q/K/V 偏置和第二个终止 ID。默认生成接受 151645 和 151643。显式禁用 EOS 时两个 ID 均不触发终止。无偏置的 SmolLM2 继续使用 `MPFX0001`。
- [CUDA Worker](../apps/worker.cpp)先读取张量索引，逐个加载、校验、转换和上传权重。输入嵌入和输出头共用设备矩阵，通过 cuBLAS 转置读取，FP32 少存 890.25 MiB。Q/K 在旋转前加偏置，V 在写分页 KV 时加偏置，复用已有 kernel。FP16 和 BF16 均使用 FP16 KV 与 FP32 累加。
- CPU FP32、在线 W8A8 Dense 和 Paged 路径均支持 QKV 偏置。CPU 使用小型模型校验，完整 1.5B 权重的性能数据仅覆盖 CUDA。旧版离线 MPFQ 没有偏置字段，导出时会明确拒绝此模型。

## 正确性与性能复测

```powershell
& $py -m miniprefix.tools.qwen_reference --model-dir $model --output out/qwen-reference.npz
& $py -m miniprefix.benchmarks.qwen_decode --worker $worker --model-dir $model --reference out/qwen-reference.npz --repeats 10 --output out/qwen-decode.json
& $py -m miniprefix.benchmarks.qwen_decode --worker $worker --model-dir $model --reference out/qwen-reference.npz --repeats 10 --backends cuda-bf16 cuda-fp16 cuda --output out/qwen-decode-confirm.json
```

[参考脚本](../tools/qwen_reference.py)从原始 safetensors 逐层载入 Transformers 4.46.3 的 Qwen2Model，在 CPU 上使用 FP32 eager 计算。对同一条提示和固定续写“中国的首都是北京。”，取最后 16 个位置的完整词表。原生 Worker 先处理一段前缀，再逐 token 追加。每种精度比较 2,430,976 个 logits。FP32 要求 Top-1 一致，且绝对误差不超过 `0.002 + 0.0002 × |参考值|`。混合精度报告误差和 Top-1，单条序列的结果不能代表通用任务质量。

| 后端 | Top-1 一致 | 平均绝对误差 | 最大绝对误差 | 平均余弦相似度 |
| --- | ---: | ---: | ---: | ---: |
| `cuda` | 16/16 | 0.000018 | 0.000996 | > 0.99999999 |
| `cuda-fp16` | 16/16 | 0.005620 | 0.239090 | 0.99999732 |
| `cuda-bf16` | 16/16 | 0.020338 | 0.373557 | 0.99997693 |

[基准脚本](../benchmarks/qwen_decode.py)按后端依次启动 Worker。每批 1 或 4 个请求，提示相同，均为 39 个 token。关闭前缀缓存与 EOS，贪心输出 16 个 token。每页 16 个 token，共 32 页，chunk 上限 64，每轮预算 256。预热 2 轮后测量 10 轮。每组核对 150 次 Graph 重放、零新增捕获、生成期间无完整 logits 回传、结束后无活跃序列和占用页。

客户端计时包含本地 IPC，排除加载、分词和参考校验。每个请求的 TPOT 等于首末 token 时间差除以 15。先取批内中位数，再取 10 轮中位数。Decode 合计吞吐等于 `批大小 × 1000 / TPOT（ms）`，不含首 token。原始报告还保留每轮 token ID、时延和包含首 token 的输出吞吐。

## RTX 4070 Laptop 8 GB 实测

Windows、NVIDIA 驱动 555.97、CUDA 12.5、Release 构建。设备权重由 Worker 的 `device_weight_bytes` 统计，FP32 为 5,888.80 MiB，两条半精度路径均为 2,944.40 MiB。KV 池预留分别为 28 和 14 MiB。这两项不含 CUDA 上下文、工作区和 Graph 分配。

第一组按 FP32、FP16、BF16 顺序运行。首次 FP32 启动时全卡可用显存只有 5,553 MiB，小于权重本身，因此用同一二进制和配置单独重测 FP32。下表保留原始结果供对照。第二组反向运行。所有测量生成的 16 个 token ID 完全一致。

| 组别 | 后端 | 加载前可用（MiB） | 单请求 TPOT（ms） | 单请求 tok/s | 4 请求 TPOT（ms） | 4 请求合计 tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 首次，未纳入汇总 | FP32 | 5,553 | 52.81 | 18.94 | 66.81 | 59.87 |
| A，复测 | FP32 | 6,726 | 29.21 | 34.23 | 30.66 | 130.48 |
| A | FP16 | 6,723 | 15.66 | 63.88 | 17.52 | 228.26 |
| A | BF16 | 6,626 | 15.93 | 62.78 | 16.98 | 235.51 |
| B | BF16 | 6,677 | 18.17 | 55.04 | 19.69 | 203.13 |
| B | FP16 | 6,640 | 16.47 | 60.71 | 17.84 | 224.23 |
| B | FP32 | 6,675 | 31.42 | 31.83 | 32.87 | 121.67 |

汇总时按精度和批大小合并 A、B 两组的 20 条逐轮记录，取中位数后计算吞吐和相对 FP32 的加速比。可用 `--backends cuda` 单独复测 FP32。比较前应核对报告中的模型哈希、Worker 哈希、配置和启动显存。

| 后端 | 请求数 | TTFT（ms） | TPOT（ms） | Decode 合计 tok/s | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1 | 34.64 | 30.18 | 33.13 | 1.00× |
| FP16 | 1 | 17.77 | 16.34 | 61.19 | 1.85× |
| BF16 | 1 | 19.88 | 18.08 | 55.32 | 1.67× |
| FP32 | 4 | 52.52 | 31.82 | 125.69 | 1.00× |
| FP16 | 4 | 21.58 | 17.84 | 224.23 | 1.78× |
| BF16 | 4 | 22.69 | 18.28 | 218.80 | 1.74× |

两组中半精度均提高了 Decode 吞吐。各精度依次运行，桌面 GPU 的频率、显存驻留和其他进程负载会随时间变化。这里没有采集 DRAM 吞吐或 SM 利用率，无法单独量化带宽、矩阵计算和主机提交开销各自的贡献。
