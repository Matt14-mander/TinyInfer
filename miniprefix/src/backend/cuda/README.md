# CUDA Backend

`CudaRunner` 初始化时解析检查点中的权重名称，按层将归一化、注意力和 MLP 权重上传至
`LayerWeights` 持有的设备缓冲区。Worker 通过 `load_cuda_runner` 按张量读取并上传。
共享嵌入模型的输出头使用 cuBLAS 转置参数，免去设备上的矩阵副本。Qwen2 的 Q/K 偏置
在 RoPE 前加入，V 偏置在写入 KV 时加入。构造完成后，Runner 只保留配置和设备权重，
`forward()` 直接按层索引访问参数，调用方可释放主机上的检查点。

`make_cuda_runner` 第四个参数为 `CudaPrecision`，默认 `FP32`。选择 `FP16` 或 `BF16`
时，Runner 按相应类型上传权重，投影使用 GemmEx，KV 池统一为 FP16。页偏移以
元素计数，设备分配和二维复制的 pitch、width 按实际类型换算为字节。
详见[混合精度与实测](../../../docs/cuda_precision.md)。

第五个参数 `CudaDecodeMode` 默认为 `Eager`。`Graph` 使用工作区里的设备位置和页表指针数组，
让同一宽度的 Decode 复用一份执行图。图先于工作区和权重销毁。[重放边界与实测](../../../docs/cuda_decode_graphs.md)

分页 KV 常驻 GPU。KVManager 管理序列、页池与前缀引用，后端负责设备页表和完成同步。
完整页复用只需更新页号，写入共享尾页前执行[跨层合并复制](../../../docs/merged_cuda_cow.md)。
追加异常时先同步再回滚，防止在途 kernel 使用已回收页面。

资源组件声明在私有 `resources.h`，实现在 `resources.cpp`。

- `Allocation`：唯一所有权、按需扩容、不缩容；扩容不保留旧内容。成功扩容才计入
  device_allocations，申请失败保留旧指针和容量；调用方负责在释放/扩容前结束设备访问。
- `StreamBlas` 管理 nonblocking stream 与绑定的 cuBLAS handle。FP32 使用 PEDANTIC math，
  混合精度使用 DEFAULT math。两者均禁止 atomics。显式 initialize 在 runner 参数校验后执行，初始化失败回收
  已有资源。checked synchronize 与析构/reset 的 best-effort 清理分开。
- `Workspace` 管理模型临时缓冲区，保留分配顺序和高水位容量。`bytes()`
  只统计 workspace，不包括权重、KV 和 block table。

Runner 析构先同步执行流，随后由各成员析构函数释放设备内存、cuBLAS handle 和执行流。
这些组件仅在 CUDA target 内编译，不成为 TinyInfer 通用设备 API 或公共 SDK 接口。
`miniprefix_cuda_resources_tests` 在真实设备上验证复用/增长、分配失败、handle 配置、
SGEMM、重复初始化/清理和异常退出；无 GPU 时仅允许非 require-device 配置 skip。

2026-10-28 重构验证：CPU CTest 51/51、CUDA CTest 59/59 通过；复用
`tools/verify_kv_manager_refactor.py` 对重构前后 worker 做严格差分，94 个检查点、
491,520 个 FP32 logits、事件/STEP_STATS 和全部 25 个 STATS 字段一致，原始证据见
[差分结果](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/cuda-resources-differential.json)。真实 worker 的
prefill、前缀共享、decode、release/退出经 Compute Sanitizer memcheck 验证为 0 errors、
0 leaked bytes，见 [过滤日志](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/cuda-resources-worker-memcheck.log)。
这是行为/资源验证，不重新声称端到端性能收益。
真实模型与基线边界见 docs/real_model.md、docs/baseline.md。

目标是完整 GPU 模型执行、GPU 常驻权重/KV、packed/ragged attention、追加、COW 与
table 的增量更新。设备资源与 completion 优先复用 TinyInfer::cuda；模型专用 kernel
放在此处，通用设备能力扩展进入 TinyInfer backend。

构建服从 `TINYINFER_ENABLE_CUDA`。CPU-only 配置不读取 CUDA header 或要求 SDK。
