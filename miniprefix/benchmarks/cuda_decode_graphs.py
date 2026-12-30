"""Paired eager/CUDA Graph decode measurements with separate timing probes."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import numpy as np

from miniprefix.benchmarks.cuda_precision import (
    BACKENDS, CONFIG, OUTPUT_TOKENS, SAMPLES, sha256, teacher_forced,
)
from miniprefix.bindings.python.client import NativeEngine


def trial(engine, prompts, key, profile=False):
    rows = {f"{key}-{i}": [] for i in range(len(prompts))}
    start = time.perf_counter_ns()
    for request, prompt in zip(rows, prompts):
        engine.submit(request, prompt, OUTPUT_TOKENS, None)
    if profile:
        # One packed prefill step produces the first token for every client.
        first = engine.step()
        if len(first) != len(prompts) or any(e["token_id"] is None for e in first):
            raise RuntimeError("expected all requests to finish prefill in one step")
        before = engine.execution_stats()
        for event in engine.events():
            if event["token_id"] is None:
                raise RuntimeError("failed profiled decode")
        after = engine.execution_stats()
        count = after["forwards"] - before["forwards"]
        if count != OUTPUT_TOKENS - 1:
            raise RuntimeError(f"unexpected number of decode forwards: {count}")
        return {field[:-3]: (after[field] - before[field]) / count / 1e6
                for field in ("host_forward_ns", "stream_forward_ns", "forward_download_ns")}

    for event in engine.events():
        if event["token_id"] is None or event["finish_reason"] not in (None, "length"):
            raise RuntimeError(f"generation failed: {event}")
        rows[event["request_id"]].append((event["received_ns"], event["token_id"]))
    if any(len(row) != OUTPUT_TOKENS for row in rows.values()):
        raise RuntimeError("incomplete generation")
    elapsed = max(row[-1][0] for row in rows.values()) - start
    return dict(
        output_tok_s=len(rows) * OUTPUT_TOKENS * 1e9 / elapsed,
        ttft_ms=[(row[0][0] - start) / 1e6 for row in rows.values()],
        tpot_ms=[(row[-1][0] - row[0][0]) / (OUTPUT_TOKENS - 1) / 1e6 for row in rows.values()],
        tokens=[[token for _, token in row] for row in rows.values()],
    )


def paired(rows, baseline):
    ratios = [row["output_tok_s"] / ref["output_tok_s"] for row, ref in zip(rows, baseline)]
    return dict(zip(("p25", "p50", "p75"), np.percentile(ratios, [25, 50, 75]).tolist()))


def measure(engines, prompts, name, repeats):
    order = list(engines)
    results = {key: [] for key in order}
    warmups = {key: [] for key in order}
    for index in range(-2, repeats):
        if index == 0:
            before = {key: engine.graph_stats() for key, engine in engines.items()}
        # Mirror adjacent trials to balance which member of a pair runs first.
        offset = (index // 2) % len(order)
        sequence = order[offset:] + order[:offset]
        if index % 2:
            sequence.reverse()
        target = warmups if index < 0 else results
        for key in sequence:
            target[key].append(trial(engines[key], prompts, f"{name}-{index}"))
        for backend in BACKENDS:
            if target[backend][-1]["tokens"] != target[backend + "-graph"][-1]["tokens"]:
                raise RuntimeError(f"greedy output differs: {backend} {name} {index}")

    summary = {}
    for key, rows in results.items():
        after = engines[key].graph_stats()
        launches = after["launches"] - before[key]["launches"]
        graph = key.endswith("-graph")
        expected = repeats * (OUTPUT_TOKENS - 1) if graph else 0
        if launches != expected or after["captures"] != before[key]["captures"]:
            raise RuntimeError(f"unexpected capture or replay count: {key} {before[key]} -> {after}")
        baseline = key[:-len("-graph")] if graph else key
        summary[key] = dict(
            launches=launches,
            output_tok_s=median(row["output_tok_s"] for row in rows),
            ttft_ms=median(t for row in rows for t in row["ttft_ms"]),
            tpot_ms=median(t for row in rows for t in row["tpot_ms"]),
            vs_fp32=paired(rows, results["cuda-graph" if graph else "cuda"]),
            vs_eager=paired(rows, results[baseline]),
        )

    # Keep CUDA events and diagnostic IPC out of the paired trials.
    for engine in engines.values():
        engine.set_execution_timing(True)
    probes = {key: [] for key in order}
    for i in range(6):
        for key in order[i:] + order[:i]:
            probes[key].append(trial(engines[key], prompts, f"probe-{name}-{i}", profile=True))
    for key, engine in engines.items():
        engine.set_execution_timing(False)
        summary[key]["probe_ms"] = {
            field: median(p[field] for p in probes[key]) for field in probes[key][0]
        }
    return dict(summary=summary, warmups=warmups, trials=results, probes_ms=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    samples = [list(map(int, line.split()[2:]))
               for line in SAMPLES.read_text(encoding="utf-8").splitlines()[:4]]
    model = args.model_dir / "model.mpf"
    report = dict(model_sha256=sha256(model), worker_sha256=sha256(args.worker),
                  repeats=args.repeats, config=CONFIG, output_tokens=OUTPUT_TOKENS,
                  workloads={}, logits={})
    with ExitStack() as stack:
        engines = {}
        for backend in BACKENDS:
            for graph in (False, True):
                key = backend + ("-graph" if graph else "")
                engines[key] = stack.enter_context(NativeEngine(
                    args.worker, model, backend, cuda_graphs=graph, **CONFIG))
                print("ready", key, flush=True)
        for batch, length in ((1, 64), (4, 32)):
            name = f"{batch}x{length}"
            prompts = [tokens[:length] for tokens in samples[:batch]]
            result = measure(engines, prompts, name, args.repeats)
            report["workloads"][name] = result
            for key, row in result["summary"].items():
                print(name, key, round(row["output_tok_s"], 2), round(row["tpot_ms"], 3),
                      round(row["vs_eager"]["p50"], 3), flush=True)
        for backend in BACKENDS:
            baseline = teacher_forced(engines[backend], samples)
            replay = teacher_forced(engines[backend + "-graph"], samples)
            if not np.array_equal(baseline, replay):
                raise RuntimeError(f"full logits differ: {backend}")
            report["logits"][backend] = dict(rows=len(replay), values=replay.size)
            print("matched logits", backend, replay.size, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
