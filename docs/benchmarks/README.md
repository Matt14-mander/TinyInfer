# Benchmark reports

This directory contains reviewed, versioned benchmark baselines. Raw JSON and
text output stays under the ignored `benchmark-results/` directory; reports
here record the environment, method, selected statistics, interpretation, and
limitations needed to reproduce a result.

## Archived measurements

The [benchmark archive](https://github.com/Matt14-mander/TinyInfer/tree/benchmarks-archive-v1)
preserves the original measurements, frozen JSON inputs and collection scripts at
commit `b13a96f`. The CPU build, CTest and MiniPrefix unit tests run without the
archive. Historical replay tests under `benchmarks/` use the archived files.

Run the following from a clean checkout. The restore commands write ignored
files to their original paths and replace any local measurements at those paths.
Keep new runs in `benchmark-results/`.

```sh
git fetch origin tag benchmarks-archive-v1
git restore --source=benchmarks-archive-v1 --worktree -- "docs/*.csv" "docs/*.json" "docs/*.log" "docs/*.gz" "docs/*/raw.txt"
git restore --source=benchmarks-archive-v1 --worktree -- "miniprefix/docs/*.json" "miniprefix/docs/*.jsonl" "miniprefix/docs/*.log" "miniprefix/docs/*.gz" "miniprefix/docs/*.tsv"
python -B -m unittest discover -s benchmarks
```

The first restore command suffices for the Python replay suite. To reproduce the
original source and data together, use a separate checkout with
`git worktree add --detach build-archive benchmarks-archive-v1`.

## Baselines

- [P11.6.5 CPU SwiGLU, RMSNorm, residual fusion and Decode RoPE](cpu-decoder-ops/README.md)
- [P11.6.6 CPU Decode tail latency and open-loop W8A8 serving](cpu-decode-stability/README.md)
- [P11.6.7 CPU load-aware waiting, attention and scheduling diagnostics](cpu-load-aware/README.md)
- [P11.7.1 W8A8 ragged Prefill and mixed batches](cpu-ragged-prefill/README.md)
- [P11.7.2 W8A8 Prefill latency, throughput, memory and stage costs](cpu-prefill-profile/README.md)
- [P11.7.3.1 Parallel Prefill Attention across requests and GQA heads](cpu-prefill-attention/README.md)
- [P11.7.3.2 Batched Prefill RoPE, SwiGLU, residual normalization and activation quantization](cpu-prefill-operators/README.md)
- [P11.7.4.1 W8A8 Prefill GEMM intensity, locality and thread scaling](cpu-prefill-gemm/README.md)
- [P11.7.4.2.1 AVX-VNNI FFN register tiles and Prefill measurements](cpu-prefill-tiles/README.md)
- [P11.7.4.2.2 Joint Prefill dispatch, panel balance and 256-row analysis](cpu-prefill-dispatch/README.md)
- [P11.7.5 W8A8 Prefill acceptance against P11.7.2, serving and logits](cpu-prefill-acceptance/README.md)
- [P11.8.1 Ordered prefix restore and safe W8A8 batching](cpu-prefix-batching/README.md)
- [P11.8.2 Dynamic token budgets and Decode latency](cpu-dynamic-budget/README.md)
- [P11.8.3 Joint TTFT and Decode scheduling](cpu-joint-latency/README.md)
- [P11.8.4 Load-aware scheduling and P11.8 acceptance](cpu-scheduling-acceptance/README.md)

- [P11.6.4 W8A8 cross-request and GQA head parallel attention](cpu-batch-attention/README.md)

- [P11.6.3 W8A8 batch profiling, AVX-VNNI and thread selection](cpu-decode-profile/README.md)

- [P11.6.2 W8A8 layer-major batched Decode GEMM](cpu-batched-decode/README.md)

- [P11.6.1 W8A8 multi-request Decode batch transactions](decode-batch/README.md)

- [P11.5 W8A8 prefix reuse, COW and two-turn replay](quantized-prefix/README.md)

- [P11.4.3 CPU segmented attention, Gather and Dense comparison](segmented-attention/README.md)

- [P11.4.2 Paged KV adapter and resident Dense KV recheck](paged-decoder/README.md)

- [P11.4.1 CPU Decoder KV storage parity and paired serving results](decoder-kv/README.md)

- [P11.3 W8A8 dense KV admission and serving baseline](dense-serving/README.md)

- [P11.2 MiniPrefix W8A8 runner parity](quantized-runner/README.md)

- [P11.1 transactional CPU append and per-position parity](cpu-append/README.md)

- [P10.7.4 CPU quantization acceptance and P11 review](cpu-acceptance/README.md)

- [P10.7.3 multi-shape calibration and tail latency](int4-stable/README.md)

- [P10.7.2.1 tile-aware GEMV calibration](int4-probe-teams/README.md)

- [P10.7.2 calibrated projection scheduler](int4-scheduler/README.md) compares
  cached Decode teams with the original and frozen P10.7.1 configurations,
  including startup calibration costs on Windows and Linux.
- [P10.7.1 INT4 projection thread scaling](int4-scaling/README.md) compares
  projection costs, worker entry latency and effective bandwidth against
  held-out Decode performance on Linux and Windows.
- [P10.6.9 cost-based layer warmup](cost-int4/README.md) measures cold startup
  and controls Linux Decode mapping order and thread affinity.
- [P10.6.8 asynchronous layer warmup](warmup-int4/README.md) compares
  full prefetch with fixed and adaptive lookahead, including cold TTFT tails,
  peak memory, continuous Decode and byte-for-byte logits checks.
- [P10.6.7 segmented validation and prefetch](prefetch-int4/README.md) compares
  eager, demand and prefetched loading with the same mapped SmolLM2 weights.

- [P10.6.6 read-only mapped INT4](mapped-int4/README.md) compares startup,
  page faults, multi-process sharing and logits on Windows and Linux.

- [P10.6.5 SmolLM2 offline INT4](offline-int4/README.md) measures direct loading
  of prepacked INT4 and mixed INT8 weights and verifies bitwise logits.

- [P10.6.4 SmolLM2 KL and next-token NLL](int4-objective/README.md) compares
  two objectives over identical mixed-precision candidates and three budgets.

- [P10.6.3 SmolLM2 joint INT8 recovery](int4-joint/README.md) compares iterative
  and additive selection at three weight budgets on an expanded evaluation set.

- [P10.6.2 SmolLM2 selective INT8](int4-selective/README.md) measures layer
  and projection sensitivity and compares selective recovery at a fixed weight budget.

- [P10.6.1 SmolLM2 mixed precision](int4-quality/README.md) evaluates group
  size and INT8 overrides for the LM head and attention projections.

- [P10.6 SmolLM2 W4A8 feasibility](int4-feasibility/README.md) compares INT4
  unpacking, streaming reads, Decode, memory and token logits against W8A8.

- [P10.5.5 SmolLM2 adaptive waits](decode-adaptive/README.md) compares
  blocking, fixed and history-dependent spin budgets with joint dispatch.

- [P10.5.4 SmolLM2 dispatch](decode-dispatch/README.md) compares bounded
  spin waits and joint W8A8 projections with blocking dispatch.

- [P10.5.3 SmolLM2 W8A8 Decode](decode-scaling/README.md) covers projection
  scheduling, worker latency, LLC counters and read throughput.

- [ROG CUDA Phase 5.4](rog-cuda-phase5.4.md): six-process fixed-target E2E gates
  passed, tiny-model CPU controls, preparation/transfer/resident timing and
  Windows process/device-wide memory snapshots with explicit limitations.

- [Mac CPU v0.3 baseline](mac-cpu-v0.3.md): Model Runtime and MatMul results on
  an Intel Core i5-8257U MacBook Pro.
- [ROG CPU v0.3 baseline](rog-cpu-v0.3.md): correctness coverage, Model Runtime,
  and MatMul results on an Intel Core i9-13980HX ROG machine.
- [Mac CPU Phase 4.2 acceptance](mac-cpu-phase4.2.md): paired graph optimization
  measurements and an unchanged ONNX control on the Intel Mac.

- [ROG CPU Phase 4.3 acceptance](rog-cpu-phase4.3.md): Gemm + ReLU fusion.
- [Mac CPU Phase 4.4 measurements](mac-cpu-phase4.4.md): prepared execution,
  preparation costs, static weights and dynamic fallback controls.
- [ROG CPU Phase 4.4 acceptance](rog-cpu-phase4.4.md): portable/native 40/40
  correctness gates, 24 scenarios per configuration, preparation components,
  persistent payload memory and performance interpretation.
- [ROG Phase 4.4 detailed statistics](rog-cpu-phase4.4-details.md): all 144
  processes, component costs, context creation and first execution.

- [Mac CPU Phase 4.5 analysis](mac-cpu-phase4.5.md): prepared execution components,
  bias/tail controls, application copies, and implementation priorities.
  [Per-process evidence](mac-cpu-phase4.5-details.md) retains p50/p95/mean.

Reports from different machines are comparable only when they use the same Git
commit, Release configuration, native-architecture policy, fixture, and
benchmark arguments.

- [Mac Phase 4.5 specialization/fusion](mac-cpu-phase4.5-fusion.md): three-mode
  paired comparison; specialization accepted locally, fusion performance pending.
  [Per-process evidence](mac-cpu-phase4.5-fusion-details.md) records all distributions.
- [ROG Phase 4.5 analysis](rog-cpu-phase4.5.md): 150 checked native/portable
  processes, component/copy diagnostics and buffer payloads.
  [Per-process evidence](rog-cpu-phase4.5-details.md) retains all timers.
- [ROG Phase 4.5 specialization/fusion](rog-cpu-phase4.5-fusion.md): 156 initial
  processes plus 18 independent control rechecks; correctness passes, native
  specialization no-bias/ReLU and fused no-op gates failed in the initial
  2026-10-09 measurements (see the targeted fix update below).
  MSVC portable is scalar width 1, not SSE2.
  [Initial/recheck evidence](rog-cpu-phase4.5-fusion-details.md) retains statistics
  and artifact hashes.
- [ROG Phase 4.5 targeted fixes](rog-cpu-phase4.5-fix.md): no-bias linear fast
  path, identity MatMul dispatch, and balanced allocation-order controls; the two
  requested native gates pass. General fusion remains experimental.
  [All intermediate and final processes](rog-cpu-phase4.5-fix-details.md) retain
  p50/p95/mean, outliers and measured source/binary hashes.
- [ROG Phase 4.5 fusion selection closure](rog-cpu-phase4.5-selection.md):
  default conservative Auto, 208 final processes, 112 target/control rechecks,
  12 extra p95 checks; scoped MSVC AVX2 acceptance with explicit fallbacks.
  [All 583 completed diagnostic/final processes](rog-cpu-phase4.5-selection-details.md)
  retain distributions, counters, payload memory and final provenance.

- [Mac Metal Phase 5.3 closeout](mac-metal-phase5.3-closeout.md): original frozen
  target passes both six-process rounds; small fixtures remain CPU-favored.
