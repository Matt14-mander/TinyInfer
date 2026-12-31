# Serving 入口与历史原型

真实模型的推理、调度和性能验证集中在 MiniPrefix。新功能通过 [Engine](../src/engine/engine.cpp) 和 [ModelRunner](../include/miniprefix/model.h) 接入，Python 客户端只负责启动 Worker、传递请求和读取结果。

| 职责 | 当前实现 |
| --- | --- |
| 请求准入、分块 Prefill 和 Decode 预算 | [Scheduler](../src/scheduler/README.md) 与 [Engine](../src/engine/) |
| 分页 KV、前缀复用与部分页写时复制 | [KVManager](../src/kv/kv_manager.cpp)、[PrefixCache](../src/kv/prefix_cache.cpp) |
| CPU 权重与前向 | [执行计划](../../src/backend/cpu/decoder_plan.cpp)、[逐层计算](../../src/backend/cpu/decoder_forward.cpp)、[增量解码与组批](../../src/backend/cpu/incremental_decode.cpp) |
| CUDA 请求、权重与前向 | [Runner](../src/backend/cuda/llama_runner.cu)、[LlamaForward](../src/backend/cuda/llama_forward.cu)、[CUDA 内核](../src/backend/cuda/llama_kernels.cuh) |
| 文本生成与 IPC | [应用入口](../apps/README.md) 与 [Python 客户端](../bindings/python/client.py) |

[历史原型](../../legacy/serving_scheduler/README.md) 保留虚拟时钟、随机小模型、旧 Worker 协议和抢占重算实验。其测试、构建脚本和验收数据随原型一起隔离。只有显式设置 `TINYINFER_BUILD_LEGACY_SERVING=ON` 才会构建旧 Worker。启用 `TINYINFER_BUILD_TESTS` 后还会注册分页 Attention 和 Python 调度回归。该开关独立于 `TINYINFER_BUILD_EXAMPLES` 和 `TINYINFER_BUILD_MINIPREFIX`。

旧实验结果只描述当时的原型。抢占重算和推测解码尚未接入 MiniPrefix 的真实模型执行路径。
