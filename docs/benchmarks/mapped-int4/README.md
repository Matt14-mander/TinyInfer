# P10.6.6 · MPFQ0003 只读映射加载

基于 [P10.6.5](../offline-int4/README.md) 的 `4dcd980`。使用 SmolLM2-135M-Instruct
和 [G64 中预算混合精度计划](../int4-objective/mix_mid.plan)。核心收益是多个进程
复用同一份权重文件的物理页。严格校验会遍历全部权重，单进程峰值工作集基本不变。

## 格式与生命周期

MPFQ0002 中 SmolLM2 的第一个 FP32 元素在文件偏移 86，不能直接作为对齐的
float 指针使用。MPFQ0003 沿用原有字段、投影次序、K4 编码和缩放系数，
在层掩码之后和每个数据块之后补零至 64 字节边界。FP32 张量、整数代码和
缩放系数分别对齐。最后是 8 字节 FNV-1a，覆盖魔数之后的头部、数据与填充。
本模型大小从 211,592,542 增至 211,592,584 字节，增加 42 字节。

- `load_mpfx_decoder` 继续支持 MPFX0001 和 MPFQ0001/2/3 的复制加载。
  `map_mpfx_decoder` 仅接受 MPFQ0003。旧文件需要从 FP32 源重新导出。
  这两个入口都检查结构、长度、填充、量化值、浮点值和校验和。
- Windows 使用 CreateFileMappingW 和 MapViewOfFile 的只读映射。
  Linux 使用 mmap 的 PROT_READ 与 MAP_PRIVATE。映射成功后关闭文件句柄。
  所有矩阵、缩放系数、嵌入、归一化向量均直接引用映射，不分配等大的权重副本。
  元数据、激活、KV 与推理工作区仍由进程持有。
- 各权重视图共享同一个映射所有者。销毁解码计划后已有上下文仍可使用，
  最后一个引用释放时解除映射。只读 Tensor 的切片仍为只读，获取可写指针会抛出异常。
  显式深拷贝会得到可写的独立副本。
- 使用期间保持文件内容及长度不变。在 Linux 上原地截断可能导致 SIGBUS。
  部署新版本应写入新路径，再切换使用它的进程。校验和仅检查损坏，不提供身份认证。
  当前为 TinyInfer CPU 解码路径，MiniPrefix 和 CUDA 未改动。

## 使用

公共 C++ 类型的布局有变化，已有构建建议完整重编。测试时 Windows 的旧增量对象
与新头文件不匹配，首次导出崩溃，完整重编及重新导出后通过。以下示例使用
已启用 examples、benchmarks 的 Release 构建。在新路径导出，已有文件不会被覆盖。

```powershell
cmake --build build-decode-native --clean-first --target tinyinfer_mpfx_quantize tinyinfer_mpfx_decode tinyinfer_checkpoint_bench tinyinfer_mpfx_decoder_tests
$src='build-miniprefix-models/smollm2-135m-instruct/model.mpf'
$plan='docs/benchmarks/int4-objective/mix_mid.plan'
$model='build-decode-native/mix-mid-v3.mpfq'
$bench='./build-decode-native/benchmarks/tinyinfer_checkpoint_bench.exe'
& ./build-decode-native/examples/tinyinfer_mpfx_quantize.exe $src $model --mapped-plan $plan
& ./build-decode-native/examples/tinyinfer_mpfx_decode.exe --map $model 1 123 567
& $bench verify-mixed $src $model $plan docs/benchmarks/int4-objective/samples.txt
python -B benchmarks/int4_mmap.py build-decode-native/map-results --bench $bench --model $model
```

```cpp
auto model = tinyinfer::cpu::map_mpfx_decoder("mix-mid-v3.mpfq", 96);
auto ctx = model.plan.create_context();
auto logits = ctx.prefill({1, 123, 567});
```

## 启动和缺页

同一台 i9-13980HX，Windows MSVC Release 和 Ubuntu WSL2 GCC 11.4 Release，
启用主机 CPU 指令。两种加载器读取同一份 MPFQ0003 文件。每组 6 对新进程，
交替启动顺序。记录进程内从开始加载到计划可用的耗时，再创建上下文与 16 线程池，
对首篇英文前 32 个 token 做 Prefill 并取贪心首 token。排除进程创建、分词和缓存准备。
每列独立取中位数。

| 系统与缓存 | 方式 | 加载 ms | 首次推理 ms | 加载至首 token ms | 峰值 MiB | 加载缺页 | 首推缺页 | 全程主缺页 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Linux 冷 | 复制 | 740.52 | 142.40 | 890.93 | 211.26 | 18,339 | 1,353.5 | 2 |
| Linux 冷 | 映射 | 456.21 | 138.62 | 594.82 | 211.09 | 4,863.5 | 1,357.5 | 1,617 |
| Linux 热 | 复制 | 552.94 | 139.26 | 704.58 | 211.28 | 18,339.5 | 1,352.5 | 2 |
| Linux 热 | 映射 | 377.74 | 129.01 | 513.02 | 211.01 | 3,249.5 | 1,358 | 2 |
| Windows 预读 | 复制 | 446.20 | 89.72 | 535.88 | 212.37 | 51,836.5 | 1,528 | — |
| Windows 预读 | 映射 | 378.74 | 92.52 | 469.87 | 212.24 | 51,793.5 | 1,534.5 | — |

[Linux 原始记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mapped-int4/linux/startup.csv) 使用 WSL2 来宾的 Linux 本地临时文件系统。
只对测试副本执行 fsync 和 POSIX_FADV_DONTNEED，热组在启动前完整顺序读取。
mincore 验证每次冷组驻留 0/51,659 页，热组全部驻留。没有清理宿主机或设备缓存，
因此冷组代表来宾页缓存冷启动，不能推断物理盘彻底冷却时的性能。
[Windows 原始记录](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mapped-int4/windows/startup.csv) 只做文件预读，不宣称测得 Windows 冷盘结果。

Linux 使用 getrusage，加载和首推缺页均为次缺页加主缺页。冷映射的主缺页增加，
但复制加载的 read 文件 I/O 并不会等量计入主缺页。冷映射加载比热映射多 78.47 ms，
其中还包含文件 I/O、预读与系统噪声，不能直接换算为单次缺页时间。
Windows 的 PageFaultCount 不区分软硬缺页。峰值取截至首 token 的进程峰值
RSS 或峰值工作集，包含映射文件页。两系统间不直接比较绝对耗时。

## 多进程共享

依次启动独立进程，每个进程加载同一文件并完成一次推理后保持上下文存活。
在 1、2、4 个进程时取快照，每种模式各一次。下表为 MiB。

| 指标 | 方式 | 1 进程 | 2 进程 | 4 进程 |
|---|---|---:|---:|---:|
| Linux 合计 PSS | 复制 | 209.35 | 417.63 | 833.68 |
| Linux 合计 PSS | 映射 | 212.93 | 218.84 | 230.33 |
| Windows 私有提交总量 | 复制 | 208.88 | 417.77 | 835.51 |
| Windows 私有提交总量 | 映射 | 6.98 | 13.93 | 27.84 |

[Linux PSS](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mapped-int4/linux/sharing.csv) 从存活进程的 smaps_rollup 读取并按共享比例分摊驻留页。
四进程合计下降约 603.35 MiB（72.4%）。[Windows 私有提交](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mapped-int4/windows/sharing.csv)
按各进程首 token 处的 PrivateUsage 累加，不含共享文件页。27.84 MiB 不能解读为
四个实例的全部物理内存。两种统计都不代表整台机器的缓存总量。

## 数值与复现

[Windows](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mapped-int4/windows/logits.csv) 和 [Linux](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/docs/benchmarks/mapped-int4/linux/logits.csv) 各使用 15 篇冻结文本。
同一平台比较复制和映射，逐篇重置，32 token Prefill 后固定输入原文 Decode 64 步。
各 975 个位置的 49,152 维 FP32 logits 均逐字节一致。Windows 还对照了同计划的
在线量化路径。未将不同平台的浮点运算结果互相作逐位比较。

```bash
cmake -S . -B build-linux-p1066 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINYINFER_BUILD_BENCHMARKS=ON -DTINYINFER_ENABLE_NATIVE_ARCH=ON
cmake --build build-linux-p1066 --target tinyinfer_mpfx_decoder_tests tinyinfer_checkpoint_bench
ctest --test-dir build-linux-p1066 -R mpfx_decoder --output-on-failure
python3 -B benchmarks/int4_mmap.py build-linux-p1066/results --bench build-linux-p1066/benchmarks/tinyinfer_checkpoint_bench --model build-decode-native/mix-mid-v3.mpfq
```

Linux 脚本在系统临时目录创建和清理单独的测试副本，需使用支持页缓存驱逐的本地文件系统。
省略 `--bench` 与 `--model` 可直接在已保存的 windows 或 linux 数据目录重算汇总。
