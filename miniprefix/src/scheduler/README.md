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
   `1 + floor(2 × 归一化等待时间)` 的权重顺序分配。前缀命中或 chunk 上限节省的行
   顺延给后面的候选。纯 Prefill 也按权重分享硬预算，无时间限制。
4. 剩余行数不足时在 Prefill 组内轮转。如果 Decode 已占满全部硬预算，
   有活跃 Prefill 等待至少 4T 时每四步保留一个 Token 给轮转的 Prefill。
   此时可跳过部分 Decode，硬预算为 1 时该步只执行 Prefill。
   此保障针对已准入请求，不绕过容量等待，也不保证首 Token 或生成间隔的绝对上限。

见 [P11.8.3 多轮对照](../../../docs/benchmarks/cpu-joint-latency/README.md)。
