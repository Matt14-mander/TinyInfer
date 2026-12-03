# CPU Transformer profile after contiguous Add lowering

The Add-only profile identified a contiguous, last-axis FP32 LayerNorm step for
width 4 with a scale vector and no bias as the next specialization. Before
LayerNorm specialization, three normalization calls accounted for
6.11–6.35 µs per forward, or 36.6–37.3% of summed instrumented node times.
All nine MatMuls together cost 3.17–3.24 µs. The four optimized Adds cost
1.45–1.50 µs. Softmax and ReLU are individually comparable to one normalization,
but each runs only once.

## Full prepared plan, 2026-12-03

On the local Intel Mac (AppleClang 17, Release, native arch), three independent
processes ran the checked-in one-block Transformer on tokens 0, 2, 4. The
ordinary timed `CpuExecutionContext::run()` used the default Add optimization.
The separate `run_profiled()` measurement times each actual prepared step from
lookup through output preparation, dispatch and release. Each process discarded
one warmup batch and reported the median of 15 batch means (100 forwards each).
The benchmark verified four fast Add hits on every profiled forward and exact
agreement with the stock plan on attention, block output and logits.

Times below are µs per forward. The node table uses fixture tensor names and
the imported node IDs printed by the benchmark. Step timings include clock
overhead. The denominator for the percentages above is the sum of step medians
within each process. Full-forward results are measured separately without
per-step clocks and exclude import, binding and output extraction.

| Node | Fixture output | Op | Run 1 | Run 2 | Run 3 |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | embedded | MatMul | 0.262 | 0.272 | 0.267 |
| 1 | hidden | Add | 0.326 | 0.318 | 0.322 |
| 2 | pre_attention | LayerNorm | 2.062 | 2.139 | 2.064 |
| 3 | query | MatMul | 0.285 | 0.281 | 0.281 |
| 4 | key | MatMul | 0.306 | 0.297 | 0.293 |
| 5 | value | MatMul | 0.382 | 0.375 | 0.375 |
| 6 | scores | Gemm | 1.907 | 1.919 | 1.895 |
| 7 | masked | Add | 0.314 | 0.303 | 0.300 |
| 8 | attention | Softmax | 2.048 | 2.093 | 2.039 |
| 9 | mixed | MatMul | 0.534 | 0.529 | 0.524 |
| 10 | projected | MatMul | 0.357 | 0.355 | 0.347 |
| 11 | after_attention | Add | 0.430 | 0.421 | 0.413 |
| 12 | pre_ffn | LayerNorm | 2.049 | 2.124 | 2.018 |
| 13 | up | MatMul | 0.341 | 0.343 | 0.330 |
| 14 | activated | ReLU | 2.011 | 1.942 | 2.005 |
| 15 | down | MatMul | 0.390 | 0.383 | 0.375 |
| 16 | block_output | Add | 0.432 | 0.424 | 0.418 |
| 17 | final_norm | LayerNorm | 2.064 | 2.082 | 2.031 |
| 18 | logits | MatMul | 0.388 | 0.390 | 0.375 |

## Candidate A/B

| Full three-position forward, µs | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Production prepared plan, Add enabled | 15.96 | 16.26 | 16.00 |
| Replay, direct Add and stock LayerNorm | 16.28 | 16.21 | 16.04 |
| Same replay with direct width-4 LayerNorm | 11.42 | 11.41 | 11.35 |

The last two rows alternate batch order and differ only in the three LayerNorm
calls. The fixture prototype reads the scale and epsilon, preserves the FP32
mean/variance reduction order, and writes to the existing arena. Its row loop
bypasses registry dispatch and generic reduction iterator setup. The benchmark
checks the candidate on all 108 public output elements across three sequences
against the ONNX oracle. The 29.2–29.8% reduction is measured on full replay.
This prototype preceded production integration.

## Production implementation

The default prepared plan caches row count and epsilon for scale-only FP32
LayerNorm with final width 4. The runtime guard on both input and scale permits
contiguous views with nonzero offsets and falls back to the registry for strided
layouts. Other widths, unscaled normalization and bias variants retain their
existing dispatch. Tests exercise non-unit scale, explicit epsilon, constant
rows (including zero epsilon), empty leading dimensions, offset views and
fallback paths.

### Production measurements

Both plans enabled contiguous Add and used identical inputs and weights. Only
`enable_width4_layer_norm` differed. Three independent Release/native processes
on the same Intel Mac alternated batch order with the protocol above.

| Microseconds per full forward | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Add enabled, stock LayerNorm | 16.246 | 16.038 | 15.382 |
| Add enabled, width-4 LayerNorm | 10.454 | 10.321 | 10.301 |
| Stock three LayerNorm steps, separately profiled | 5.994 | 5.846 | 6.512 |
| Specialized three steps, separately profiled | 0.674 | 0.670 | 1.047 |

The uninstrumented full forward improved by 33.0–35.7% on the fixture.
Each default forward dispatched four direct Adds and three direct LayerNorms.
Across three input sequences all 108 public output values equaled the Add-only
plan's results and passed the ONNX reference tolerance. All 49 CPU-build tests
passed. These timings apply to full prepared forwards on this fixture.

## Reproduction

Use the Release/native [benchmark configuration](../../benchmarks/README.md),
then run from the repository root:

```sh
cmake --build build-bench --target tinyinfer_transformer_bottleneck
for run in 1 2 3; do build-bench/benchmarks/tinyinfer_transformer_bottleneck; done
```

Read `prepared_node` for Add-only step timings and `prepared_norm_node` for
the current default plan. The two `prepared_add_on` rows compare uninstrumented
production forwards while toggling only the LayerNorm specialization. The two `replay_add_on` rows isolate the LayerNorm
candidate. The older `node_mean_us` rows profile the historical stock replay.
