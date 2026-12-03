# First CPU Transformer lowering decision

Select a prepared CPU execution step for equal-shape contiguous FP32 Add.
The three-position Transformer contains four such nodes (position embedding,
causal mask, attention residual, FFN residual). They add just 45 pairs of
floats per full forward. The current Add kernel constructs iteration machinery
for broadcasting and strides on each invocation. A direct loop over the same
inputs and outputs gave a repeatable end-to-end improvement.

## Measurement

Local Intel x86_64 Mac, AppleClang 17, Release, native architecture enabled.
The checked-in graph has one head, one block, hidden width 4 and FFN width 8.
Three independent processes ran the same tokens (0, 2, 4) and weights. Each
cell is the median batch time divided by 100 runs, in microseconds, over 15
measured batches. Model import, plan creation, input binding and retrieval of
Graph outputs are outside the timers. Decoder calls include returning and
destroying their independent last-position logits.

| Path | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Ordinary CPU Graph, all 3 positions | 99.72 | 99.48 | 106.51 |
| Prepared CPU Graph, all 3 positions | 26.41 | 26.22 | 28.47 |
| Decoder prefill, reset + 3 tokens | 108.39 | 109.83 | 122.84 |
| Decoder decode, 1 token after 2 | 35.54 | 35.44 | 35.90 |
| Prepared-step replay, stock Add | 26.53 | 26.57 | 26.87 |
| Same replay, direct Add | 16.37 | 16.35 | 16.53 |

The decoder stages a two-token prefix in each independent context before the
decode timer starts. Its one-row computation and output contract differ from
the static Graph. The paired comparison is between the last two rows only.

A separate instrumented pass times each baseline replay node over 100 forwards.
In process 2 the four Add nodes together took 9.96 µs per forward, the three
LayerNorm nodes 6.11 µs, and all nine MatMul nodes 2.50 µs combined. Dynamic
score Gemm took another 1.63 µs. Node timers include registry/kernel and output
setup and have clock overhead. Uninstrumented runs determine the decision.

Replay uses the plan order, packed constant MatMul kernel, existing operator
registry and the same arena/release policy. Control and prototype alternate
batch order. Both write the same 19 node outputs into a 336-byte activation
arena. The four Adds still logically read 360 bytes and write 180 bytes of
FP32 payload per forward (shape-derived, not hardware counters). Reducing
iteration setup and dispatch on these small shapes sufficed for a 38% reduction
in replay time across all three processes. This experiment measures the combined
effect of bypassing registry dispatch and the generic Add kernel. It establishes
neither a decode speedup nor a bandwidth bottleneck.

## Implementation boundary and acceptance

During CpuExecutionPlan construction, identify FP32 Add with identical operand
shapes and record its element count. At execution, guard operand contiguity,
write into the existing planned output, and retain the registry path for
broadcasting or unsupported layouts. Preserve storage offsets for contiguous
views. The current Graph and prepared-step representation carry the necessary
information. A lower-level IR or a fused residual/LayerNorm operator would add
scope without being required for this measured gain.

## Production acceptance (2026-12-03)

The default CpuExecutionPlan now selects the guarded Add step. Three fresh
processes ran the stock and optimized plans in the same Release/native binary
on the Intel Mac. Both used identical tokens, weights, arena layout and Gemm
settings. Only `enable_contiguous_add` differed. Each process discarded a
warmup batch per variant and alternated execution order across 15 measured
batches of 100 forwards. Times cover a full synchronous prepared `run()`;
plan construction, input binding and output copies are outside the timer.

| Median batch time per forward, µs | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Stock prepared plan | 25.75 | 25.32 | 25.50 |
| Default prepared plan | 16.11 | 15.99 | 16.43 |

The four Add nodes used the direct loop on every optimized forward. Across
the three fixture sequences, all 108 public output elements (attention, block
output and logits) compared equal between the two plans and passed the ONNX
reference tolerance. The prepared-plan tests additionally exercised broadcast
selection, runtime strided fallback on each operand, a contiguous offset view,
scalar input and empty input. All 49 CPU-build tests passed. These timings
apply to the three-position fixture and full prepared forward.

## Reproduction

Use the Release/native [benchmark build instructions](../../benchmarks/README.md),
then run the following from the repository root. The executable checks all
three fixture samples against ONNX reference outputs in both replay modes
(tolerance 1e-5 times one plus the absolute reference value) before reporting
the A/B result.

```sh
cmake --build build-bench --target tinyinfer_transformer_bottleneck
for run in 1 2 3; do build-bench/benchmarks/tinyinfer_transformer_bottleneck; done
```
