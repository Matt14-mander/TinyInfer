# CPU Transformer FFN MatMul + ReLU

The three-token fixture projects the FFN input [3,4] through a constant [4,8]
weight, applies ReLU to the [3,8] result, then projects back to width 4.
On the imported graph, the prepared plan packs the first projection's weight
and dispatches a separate ReLU. The existing graph pass previously matched a
Gemm producer only.

GemmActivationFusionPass now also accepts rank-2 MatMul. The product must have
one consumer and cannot be a graph output. The replacement uses the existing
two-input FusedGemmActivation with unit alpha, no transpose, no bias and ReLU.
Only the FFN up projection matches. The graph shrinks from 19 nodes to 18.
The memory planner removes the 96-byte product and repacks lifetimes, reducing
the activation arena from 336 to 304 bytes.

## Measurement

The benchmark compares public prepared contexts with identical FP32 weights
and tokens (0, 2, 4). Four contiguous Adds and three width-4 LayerNorms execute
in every variant. The first pair compares the imported graph against the
rewritten graph in Auto mode. The second pair uses the rewritten graph on
both sides and changes only the epilogue mode. On this Intel Mac, Auto uses
packed MatMul followed by an in-place ReLU traversal. Explicit Fused applies
ReLU in the packed matrix kernel before the final store. Runtime counters
distinguish the two paths.

Each pair alternates batch order. Each cell reports the median of 15 batch
means in microseconds per complete forward (100 runs per batch after one
warmup batch). Import, rewriting, plan preparation, input binding and output
copying are outside the timer. Run three independent Release/native processes
using the [benchmark build configuration](../../benchmarks/README.md).

```sh
cmake --build build-bench --target tinyinfer_transformer_bottleneck
for run in 1 2 3; do build-bench/benchmarks/tinyinfer_transformer_bottleneck; done
```

## Results and decision (2026-12-04)

| Full forward, µs | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Original graph | 17.60 | 31.08 | 21.33 |
| Rewritten graph, Auto | 14.00 | 24.99 | 18.85 |
| Rewritten graph, Auto (second paired comparison) | 13.44 | 23.56 | 17.60 |
| Rewritten graph, forced register fusion | 13.54 | 25.88 | 18.12 |

Absolute timings varied between processes. In the first comparison, graph
fusion reduced the median within each process by 11.6–20.5%. In the second,
forcing register fusion took 0.7–9.8% longer. Each Auto forward counted one
specialized epilogue and zero register fusions. Each forced forward counted
one register fusion.

The Transformer example now runs GemmActivationFusionPass before preparing
the model and keeps Auto epilogue selection. General CpuExecutionPlan callers
can select this pass explicitly. The evidence covers the measured fixture and
warm forwards. A cold one-shot invocation also pays the graph rewrite cost.

For each of the three fixture sequences, the two rewritten plans' attention,
block output and logits matched the original within the ONNX test tolerance
of 1e-5 times one plus the absolute reference value (108 elements per plan).
Regression tests also exercise an exported MatMul result and a product with an
additional consumer. All 50 CPU-build tests passed.
