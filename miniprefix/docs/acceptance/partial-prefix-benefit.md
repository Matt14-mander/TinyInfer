# 非整页前缀复用成本与收益

每个组合 5 次无耗时插桩测量，另有 1 次 profiling；模型 FP32，页长 16，输出 8 tokens。
时间包含 submit/step IPC 和事件交付，不包含加载、tokenization、warmup、prime、统计查询与 clear。
吞吐是单请求输出 token/s，不代表并发饱和吞吐。CPU/CUDA 顺序执行；下表为中位数，原始 JSON 保留范围与逐次结果。

|后端|负载|模式|复用 tokens|TTFT ms|TPOT ms|输出 tok/s|COW 页|COW MiB|复制 ms*|查找 µs*|发布 µs*|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|cpu|identical-tail|off|0|645.848|87.450|6.24|0|0.000|0.000|0.60|2.90|
|cpu|identical-tail|cold|0|695.409|80.863|6.33|6|1.318|0.465|1.00|47.50|
|cpu|identical-tail|hot|30|90.310|93.144|10.13|1|0.615|0.111|2.50|17.00|
|cpu|multi-turn|off|0|793.293|97.432|5.60|0|0.000|0.000|0.60|3.60|
|cpu|multi-turn|cold|0|889.218|98.303|5.20|7|3.691|0.799|0.80|66.00|
|cpu|multi-turn|hot|38|185.351|93.821|10.24|8|3.955|0.786|3.30|70.10|
|cpu|in-page-branch|off|0|671.134|89.313|6.44|0|0.000|0.000|0.50|3.20|
|cpu|in-page-branch|cold|0|643.397|81.744|6.96|6|1.318|0.284|1.90|58.50|
|cpu|in-page-branch|hot|17|313.745|70.217|9.64|7|1.362|0.226|2.10|43.70|
|cpu|zero-sharing|off|0|639.630|78.325|6.67|0|0.000|0.000|0.70|5.30|
|cpu|zero-sharing|cold|0|657.393|81.268|6.52|6|1.318|0.270|1.00|48.40|
|cpu|zero-sharing|hot|0|737.386|86.736|6.11|6|1.318|0.287|1.80|90.60|
|cuda|identical-tail|off|0|20.462|9.508|91.94|0|0.000|0.000|0.40|3.60|
|cuda|identical-tail|cold|0|16.805|8.203|107.78|6|1.318|5.597|0.60|25.60|
|cuda|identical-tail|hot|30|8.714|7.272|134.19|1|0.615|0.662|2.30|11.40|
|cuda|multi-turn|off|0|26.286|8.658|92.07|0|0.000|0.000|0.30|2.70|
|cuda|multi-turn|cold|0|26.087|8.645|92.65|7|3.691|6.590|0.80|38.80|
|cuda|multi-turn|hot|38|9.674|10.282|97.98|8|3.955|12.308|3.40|37.60|
|cuda|in-page-branch|off|0|21.483|9.475|91.10|0|0.000|0.000|0.40|2.70|
|cuda|in-page-branch|cold|0|17.372|9.948|92.02|6|1.318|8.021|1.10|28.40|
|cuda|in-page-branch|hot|17|10.269|10.391|96.38|7|1.362|10.339|2.70|35.60|
|cuda|zero-sharing|off|0|18.836|8.203|107.73|0|0.000|0.000|0.30|3.00|
|cuda|zero-sharing|cold|0|18.832|8.861|99.42|6|1.318|5.470|0.90|25.70|
|cuda|zero-sharing|hot|0|18.384|7.980|108.07|6|1.318|7.661|1.30|31.90|

*耗时来自单独 profiling 轮次，不能与无插桩延迟直接相减；CUDA 复制区间由同一 stream 的 event 测量，可能包含提交间隙。
查找/发布为 KVManager 主机时间，包含对应元数据及引用操作；复制字节为所有层 K+V 的有效部分，不包含未使用尾部。

|后端|负载|off/hot TTFT 配对加速比中位数|hot/off 吞吐配对加速比中位数|
|---|---|---:|---:|
|cpu|identical-tail|7.151|1.583|
|cpu|multi-turn|4.742|1.768|
|cpu|in-page-branch|1.976|1.562|
|cpu|zero-sharing|0.896|0.832|
|cuda|identical-tail|2.643|1.562|
|cuda|multi-turn|2.585|1.117|
|cuda|in-page-branch|2.328|1.323|
|cuda|zero-sharing|1.030|1.083|

加速比小于 1 表示退化。hot 的预填充/生成 prime 成本未计入，热缓存收益需要后续请求摊销。
cold 相对 off 同时反映缓存发布、COW 和索引开销；本实验没有旧版整页缓存对照，不能将全部热缓存收益归因于非整页新增能力。

原始数据：[JSON](https://github.com/Matt14-mander/TinyInfer/blob/benchmarks-archive-v1/miniprefix/docs/acceptance/partial-prefix-benefit.json)。模型 SHA256：`fe826f487690854ac806197b60edffc2c76c6c446eede6b188e47763deae7aef`。
