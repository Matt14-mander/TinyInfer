# 应用入口

## 启动 Worker

`miniprefix_worker` 支持 CPU 后端，`miniprefix_cuda_worker` 还支持 CUDA。
从仓库根目录[准备模型](../docs/real_model.md#准备与运行)后，可以直接启动原生 Worker。
它从 stdin 读取协议命令，向 stdout 输出握手和响应。Windows 请在可执行文件名后加 `.exe`。

```sh
build-serve/miniprefix/miniprefix_worker --help
build-serve/miniprefix/miniprefix_worker --model build-miniprefix-models/smollm2-135m-instruct/model.mpf \
  --backend cpu-w8a8-paged --context 128 --threads 2 --affinity performance-first \
  --cpu-policy adaptive --latency-policy auto --decode-target-us 65000
```

具名参数支持 `--key value` 和 `--key=value`，可以任意排序。只有 `--model` 必填。
`python -m miniprefix.apps.generate` 使用 `--worker` 和 `--model-dir` 指定程序和模型目录，
用 `--prompt` 输入文本，其余 Worker 选项同名。Python 客户端把连字符换成下划线。

```python
from miniprefix.bindings.python.client import NativeEngine

with NativeEngine("build-serve/miniprefix/miniprefix_worker",
                  "build-miniprefix-models/smollm2-135m-instruct/model.mpf",
                  backend="cpu-w8a8-paged", context=128, threads=2,
                  affinity="performance-first", cpu_policy="adaptive",
                  latency_policy="auto", decode_target_us=65000) as engine:
    engine.submit("demo", [1, 504, 3575], max_new_tokens=8)
    for event in engine.events():
        print(event)
```

## HTTP 服务

从仓库根目录启动。使用[准备模型](../docs/real_model.md#准备与运行)的 Python 环境（3.9+），
重新编译 Worker 以支持采样，在 Windows 上给 Worker 路径加 `.exe`。

```sh
python -m pip install -r miniprefix/apps/requirements-serve.txt
python -m miniprefix.apps.serve --worker build-serve/miniprefix/miniprefix_worker \
  --model-dir build-miniprefix-models/smollm2-135m-instruct \
  --backend cpu-w8a8-paged --threads 4 --batch-size 2 --prefix-cache-blocks 32
```

默认监听 `127.0.0.1:8000`，可用 `--host`、`--port` 和 `--served-model-name` 指定地址和模型名。
服务没有鉴权，仅适合本地或受信任的环境。CUDA 可换用 `miniprefix_cuda_worker` 和
`--backend cuda-fp16 --cuda-graphs`，去掉 CPU 专用的 `--threads`。

从另一终端运行以下示例。调用端需要 `openai` Python 包，SDK 使用的密钥是本地占位值。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
stream = client.chat.completions.create(
    model="miniprefix",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    temperature=0.7, top_p=0.9, max_tokens=32, stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

`POST /v1/chat/completions` 实现单模型、单候选文本对话。每轮提供完整的 `messages`，
支持 `system`、`user` 和 `assistant` 角色，`content` 为字符串。工具调用、多模态和自定义停止串均未实现。

| 字段 | 默认值 | 规则 |
| --- | --- | --- |
| `model` | 必填 | 与启动时的模型名匹配，默认名为 `miniprefix` |
| `max_tokens` 或 `max_completion_tokens` | 32 | 正整数。模板化后的输入长度加输出上限不能超过 `--context` |
| `temperature` | 1 | 0–2，设为 0 时贪心解码 |
| `top_p` | 1 | 0–1，保留累计概率达到阈值的最小候选集。0 取最大值，1 保留全部 |
| `stream` | `false` | 默认返回带 `usage` 的 JSON。开启后依次发送角色、文本增量、`stop` 或 `length` 结束帧和 `data: [DONE]` |

所有连接共享一个 `NativeEngine`。同一时刻仅一个任务读写 Worker 管道，按请求 ID 分发每次
`step()` 的事件。客户端断开后，在当前步骤结束时取消仍在排队或生成的请求。参数错误返回
400，未知模型返回 404，队列或事件容量耗尽返回 429。生成失败在发送响应头前返回 503，
已经开始的 SSE 流则发送错误事件并结束。

Python 直接调用 `engine.submit(..., temperature=0.7, top_p=0.9)` 可使用同一采样路径。
为兼容现有调用，`NativeEngine.submit` 的默认温度保留为 0。纯贪心 CUDA 批次只下载选中的 ID。
批次中若有一行需要随机采样，Worker 会下载该批次的 FP32 logits，由 C++ 在主机侧完成采样，
Python 仍只接收 token 事件。

## 配置与默认值

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--backend` | `cpu` | 另可选 `cpu-w8a8`、`cpu-w8a8-paged`、`cuda`、`cuda-fp16`、`cuda-bf16` |
| `--threads` | FP32 CPU 为 1，W8A8 为 4 | CPU 线程池大小，范围 1–1024，含调用线程。FP32 只并行大矩阵投影，实际参与数随工作量变化 |
| `--affinity` | `unbound` | `performance`、`efficiency` 选择核类型，`performance-first` 优先使用性能核 |
| `--cpu-policy` | `blocking` | `adaptive` 启用负载感知等待，自旋上限为 8 µs，W8A8 还会调整 Attention 线程数 |
| `--context`、`--batch-size` | 512、2 | 序列长度上限和最大批大小 |
| `--token-budget`、`--chunk-size` | 32、16 | 每步 token 预算和单次 Prefill 分块大小 |
| `--latency-policy`、`--decode-target-us` | `fixed`、0 | Decode 步耗时软目标，单位为微秒。正数目标默认选择 `dynamic`，也可选择 `joint` 或 `auto` |
| `--block-tokens`、`--kv-blocks`、`--prefix-cache-blocks` | 16、128、0 | 分页大小、总页数、前缀缓存容量。前缀缓存默认关闭 |
| `--dense-kv-bytes` | `SIZE_MAX` | 仅 `cpu-w8a8` 接受该字节预算，该后端不支持自定义分页参数 |
| `--max-waiting-requests`、`--max-event-slots` | 1024、65536 | 排队请求数与事件槽位上限 |
| `--history-capacity`、`--history-ttl-ms` | 4096、300000 | 终态请求 ID 保留数量和时长，允许为 0 |
| `--cuda-graphs` | 关闭 | 无值开关，仅 CUDA 后端支持 |

线程池配置仅适用于 CPU 后端。线程数控制算子并行度，单个 Worker 仍按顺序处理 IPC 命令。
Linux 在进程允许的 CPU 集合内按物理核选取，Windows 显式绑核需要单处理器组和可区分的核类型。
macOS 使用 QoS 偏好，由系统分配具体核心。显式选择的核或调度槽位不足时启动失败。

## 兼容性

- 旧的 `MODEL BACKEND CONTEXT ...` 位置参数仍可用，后面可以追加具名选项。同一项重复设置会报错。
- W8A8 未传 `--cpu-policy` 时读取 `MINIPREFIX_CPU_POLICY`。
- 未传两个延迟选项中的任何一个时，读取 `MINIPREFIX_DECODE_TARGET_US`、
  `MINIPREFIX_JOINT_LATENCY` 和 `MINIPREFIX_AUTO_LATENCY`。显式传入任一选项就忽略这三个变量。
  `fixed` 要求目标为 0 或省略，其他策略要求正数目标。详见[调度策略](../src/scheduler/README.md)。
- Python 客户端仅在旧 Worker 返回位置参数用法提示时重试旧格式。旧程序不支持的线程池选项会报错。

## 本地协议

`worker_config.cpp` 解析和校验启动参数，`worker.cpp` 负责加载权重并创建 Runner 和 Engine。
两个 Worker 通过 `miniprefix_worker_protocol` 静态库复用以下私有组件。

- command：解析 stdin 行并保持 v3 的校验顺序，无 Engine/runner 副作用。
- response：编码 READY、OK/ERROR、事件、9 位有效数字 logits、STEP_STATS 和 25 字段 STATS。
- diagnostics：管理 `reference/` ID 与 FORWARD/REUSE/CACHE/RELEASE/CLEAR_PREFIX，
  保留创建成功但 append/reuse 失败后的序列状态，与 Engine 请求 ID 隔离。
- session：分发命令，逐行捕获异常、编码错误并 flush；QUIT 成功时立即返回，EOF
  不额外提交 shutdown，资源清理由 Engine 析构负责。

温度采样增加 `SUBMIT_SAMPLE id limit eos timeout_ms temperature top_p count tokens...`。
贪心请求仍使用 `SUBMIT` 或 `SUBMIT_TIMEOUT`，旧版 Worker 收到新命令会报错。

保持现有协议宽松规则：忽略尾随字段，沿用流式整数解析；CACHE/RELEASE/CANCEL 的 ID
校验仍由下游处理。事件不额外编码 error_message，错误文本、字段顺序、握手版本不变。
Engine 进入 failed 后，FORWARD/REUSE/CACHE/RELEASE/CLEAR_PREFIX 也拒绝执行，避免
绕过 Engine 使用同一故障后端；STATS/STEP_STATS 仍可读取，QUIT 可重试 shutdown 清理。
解析/编码/状态轨迹由 miniprefix_worker_protocol_tests 验证。真实 worker 的完整输出
差分证据见 [CPU](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/worker-protocol-cpu.json) 与
[CUDA](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/worker-protocol-cuda.json)，使用 tools/verify_worker_protocol.py 复现。

HTTP 与 CLI 入口共用 Worker 参数和原生调度器。无需权重即可使用
`python -m unittest miniprefix.tests.test_serve -v` 运行本地 HTTP/SSE 回归。
