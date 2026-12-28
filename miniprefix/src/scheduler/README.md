# Scheduler

当前实现为独立 C++17 策略组件，接口在 `include/miniprefix/scheduler.h`，
实现位于此目录，链接目标 `MiniPrefix::scheduler`，仅依赖公共 contracts。

- `admission_count` 在每轮开始决定 FIFO waiting 队列可补入多少请求。
- `plan` 先调度已有 decoder，默认各组保持 active 顺序。
- `SchedulePlan::take_input` 分配一个 decode token，或受 suffix、chunk 和剩余预算
  三者约束的 prefill chunk。每个候选每轮只执行一次，剩余预算不重访请求。
- Engine 在候选有预算时才创建序列并恢复前缀，然后确定 chunk。前面的请求可在
  同一步发布缓存，供后面的请求使用；复用 token 不消耗输入预算。
- 完成/取消后的空位只在下一次 step 开始补入。Engine 另通过 KVManager 预约协调容量准入，
  容量不足时可少于 admission_count 给出的槽位上限，见 [容量准入](../../docs/capacity_admission.md)。

Engine 继续拥有 waiting/active 状态与生命周期、调用 runner、采样并提交事件；
Scheduler 不持有请求、KV lease、设备地址，也不执行 kernel。计划中的 active 索引
只在本轮有效，Engine 执行计划期间不删除或重排 active，最后统一移除已完成请求。

回归：`miniprefix_scheduler_tests` 比较原有两遍排序/预算策略的 756 种组合；
`miniprefix_engine_prefill_tests` 覆盖跨步轨迹、同一步前缀发布/复用、延迟创建、
边界补入、取消、终态和统计。

## 动态预算

设置 `EngineConfig::decode_target_us` 或 Worker 环境变量 `MINIPREFIX_DECODE_TARGET_US`。
默认 0 保留固定预算。正数表示有 Decode 时每步的软目标（微秒）。
每个 Engine 单独维护成本估计，初始单行 Decode 15 ms，Prefill 每 Token 1 ms。
纯 Decode 以 `1 + 0.15 × (行数 - 1)` 折算批量开销。纯 Prefill 按实际计算行数更新，
混合步至少有 8 行 Prefill 才扣除预测的 Decode 时间再更新 Prefill 成本。
采样覆盖计划生成后到删除完成请求前的执行时间，样本限制在旧值的 0.25 到 4 倍，
新样本权重 25%。不会把排队、准入和客户端开销算进预测。

混合步给 Decode 每请求预留一个 Token，再用剩余时间除以 Prefill 单价向下取整。
在硬预算允许时每个 Prefill 至少前进一行，纯 Prefill 可使用全部硬预算。
恢复前缀后按剩余候选均分，向上取整并受实际后缀和 chunk 上限约束。
短后缀余量留给后续候选。硬预算不足时在相应阶段内按步轮转，
若 Decode 用尽硬预算则 Prefill 仍需等待。没有抢占或延迟上界保证。
见 [P11.8.2 实测与使用限制](../../../docs/benchmarks/cpu-dynamic-budget/README.md)。

## 联合调度

在正数目标 T 上启用 `EngineConfig::joint_latency` 或 `MINIPREFIX_JOINT_LATENCY=1`。
默认关闭。Worker 只接受 0 或 1。开启时未指定正数目标会在启动时报告配置错误。

1. 每个请求从 Engine 接收时开始计时。每步使用和超时检查相同的时钟快照，
   把已准入且尚未产生首 Token 的请求等待时间除以 4T，在 [0, 1] 内截断。
   包含准入前在 Engine 内的等待，不包含客户端未提交的时间。FIFO 和 KV 容量检查不变。
2. 设 A 为当前最大的归一化等待时间。对含 Decode 的执行步计算
   `clamp(耗时 / T - 1, 0, 1)`，以 35% 新样本权重维护指数移动平均 P。
   这用执行耗时估计生成间隔。客户端可见的 ITL 另由实测统计。
   混合步采用 `T × (1 + 0.10 × A × max(0, 1 - 4P) - 0.30 × P)`，
   再扣除预测的 Decode 成本。压力达到 0.25 后不再为等待时间放宽目标。
3. 硬预算足够时，每条 Prefill 至少留一行。混合步的最低总配额额外增加
   `floor(3A)` 行，最多用完 Decode 留下的额度。剩余行数按每个请求
   `16 + floor(32 × (等待时间 - 最短等待) / max(4T, 最长等待 - 最短等待))` 的权重顺序分配。
   最短、最长只看本步活跃 Prefill。加上相同的排队时间不会改变相对权重。
   绝对年龄达到 4T 后仍能区分新旧请求，最大权重比为 3。前缀命中或 chunk 上限节省的行
   顺延给后面的候选。纯 Prefill 也按权重分享硬预算，无时间限制。
4. 剩余行数不足时在 Prefill 组内轮转。如果 Decode 已占满全部硬预算，
   有活跃 Prefill 等待至少 4T 时每四步保留一个 Token 给轮转的 Prefill。
   此时可跳过部分 Decode，硬预算为 1 时该步只执行 Prefill。
   此保障针对已准入请求，不绕过容量等待，也不保证首 Token 或生成间隔的绝对上限。

见 [P11.8.3 多轮对照](../../../docs/benchmarks/cpu-joint-latency/README.md)。

## P11.8.4 自动模式

设置正数目标 T 和 `EngineConfig::auto_latency=true` 或 Worker 的 `MINIPREFIX_AUTO_LATENCY=1`。
不可同时指定联合模式。每次完成准入后从上至下选择首条满足的规则。

|条件|策略|原因编号|
|---|---|---|
|有 Prefill 且 Decode 请求数达到硬 Token 上限|联合，保留最小服务机制|5|
|仅一个活跃请求|固定|1|
|近期执行超时，仍在冷却期|动态|4|
|仍有请求排队、活跃槽位占比至少 75%，或全部是 Decode|动态|3|
|其余有 Prefill 的轻载步|联合|2|

包含 Decode 的步骤若耗时超出基础目标 20% 或压力均值 P 达到 0.10，重新设置四步冷却。
仅未再次触发阈值且含 Decode 的步骤消耗冷却计数。单请求和最小服务规则优先。
自动模式各分区共享本 Engine 的执行成本估计，不重置请求状态、KV 或历史。
手工指定策略的原因编号为 0。固定预算仍为无参数默认值。

### 调度观测

Worker 命令 `SCHEDULING_STATS` 返回 18 个整数。Python 使用 `NativeEngine.scheduling_stats()`。
已有 `STEP_STATS` 和 `STATS` 字段不变。前 13 项为 Engine 生命周期累计值，测量时取窗口前后差。

|字段|含义|
|---|---|
|fixed, dynamic, joint|按实际选用策略统计的执行步数|
|busy, pressure, service|分别为原因 3、4、5 的步数，service 计选中保障规则的次数|
|plan_ns|含超时检查、准入和计划生成的时间|
|prefill_ns, decode_ns, mixed_ns|按实际执行的 Token 类型归类的总时间，含恢复、计算、采样和发布|
|budget, used|计划可用行数和实际执行行数，命中的前缀不计入 used|
|overruns|含 Decode 且执行时间超过配置基础目标的步数，无目标时为零|
|last_policy, last_reason|最近执行的策略（固定 0、动态 1、联合 2）及上表原因|
|last_budget, last_target_us, last_execution_ns|最近计划行数、目标微秒和实际耗时纳秒，固定策略目标记 0|

无活跃请求的空轮不刷新记录。调度执行时间不包括外部请求提交、客户端轮询或 IPC，
也不等同于单个模型算子的 kernel 时间。详见 [P11.8 综合验收](../../../docs/benchmarks/cpu-scheduling-acceptance/README.md)。
