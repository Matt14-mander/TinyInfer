"""Compare CUDA precisions on a fixed SmolLM2 checkpoint and token histories."""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import numpy as np

from miniprefix.bindings.python.client import NativeEngine


BACKENDS = ("cuda", "cuda-fp16", "cuda-bf16")
SAMPLES = Path(__file__).resolve().parents[2] / "docs/benchmarks/int4-objective/samples.txt"
CONFIG = dict(context=128, batch_size=4, token_budget=128, chunk_size=64,
              block_tokens=16, kv_blocks=128, prefix_cache_blocks=0)
OUTPUT_TOKENS = 16


def teacher_forced(engine, samples):
    """Collect full logits outside timed generation. All modes see the same tokens."""
    rows = []
    for i, tokens in enumerate(samples[:3]):
        key = f"reference-{i}"
        rows.append(engine.forward(key, tokens[:32]))
        for token in tokens[32:47]:
            rows.append(engine.forward(key, [token]))
        engine.release(key)
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite logits")
    return values


def agreement(reference, values):
    error = np.abs(values - reference)
    lengths = np.linalg.norm(values, axis=1) * np.linalg.norm(reference, axis=1)
    matches = values.argmax(axis=1) == reference.argmax(axis=1)
    return dict(
        rows=len(values), top1_matches=int(matches.sum()),
        mean_abs=float(error.mean()), max_abs=float(error.max()),
        mean_cosine=float(np.mean((values * reference).sum(axis=1) / lengths)),
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(engine, prompts, trial):
    """Time a simultaneous arrival, including worker IPC and the final token."""
    arrivals = {f"{trial}-{i}": [] for i in range(len(prompts))}
    start = time.perf_counter_ns()
    for key, prompt in zip(arrivals, prompts):
        engine.submit(key, prompt, max_new_tokens=OUTPUT_TOKENS, eos_token_id=None)
    for event in engine.events():
        if event["token_id"] is None or event["finish_reason"] not in (None, "length"):
            raise RuntimeError(f"unexpected generation event {event}")
        arrivals[event["request_id"]].append(event["received_ns"])
    if any(len(row) != OUTPUT_TOKENS for row in arrivals.values()):
        raise RuntimeError("incomplete generation")
    elapsed = max(row[-1] for row in arrivals.values()) - start
    return dict(output_tok_s=len(prompts) * OUTPUT_TOKENS * 1e9 / elapsed,
                ttft_ms=[(row[0] - start) / 1e6 for row in arrivals.values()],
                tpot_ms=[(row[-1] - row[0]) / (OUTPUT_TOKENS - 1) / 1e6
                         for row in arrivals.values()])


def benchmark(engines, prompts, name, repeats):
    trials = {key: [] for key in engines}
    for trial in range(-2, repeats):
        # Rotate the first backend so every mode runs in every position.
        offset = trial % len(BACKENDS)
        for key in BACKENDS[offset:] + BACKENDS[:offset]:
            result = generate(engines[key], prompts, f"{name}-{trial}")
            if trial >= 0:
                trials[key].append(result)
    summary = {}
    for key, rows in trials.items():
        summary[key] = dict(output_tok_s=median(row["output_tok_s"] for row in rows),
                            ttft_ms=median(t for row in rows for t in row["ttft_ms"]),
                            tpot_ms=median(t for row in rows for t in row["tpot_ms"]))
    speedups = {}
    for key in BACKENDS[1:]:
        ratios = [mixed["output_tok_s"] / base["output_tok_s"]
                  for mixed, base in zip(trials[key], trials["cuda"])]
        speedups[key] = dict(zip(("p25", "p50", "p75"), np.percentile(
            ratios, [25, 50, 75]).tolist()))
    return dict(medians=summary, paired_output_speedup=speedups, trials=trials)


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
    report = dict(model=args.model_dir.name, model_sha256=sha256(model),
                  worker_sha256=sha256(args.worker), config=CONFIG, output_tokens=OUTPUT_TOKENS,
                  warmups=2, repeats=args.repeats, agreement={}, memory={}, workloads={})
    with ExitStack() as stack:
        engines = {}
        for name in BACKENDS:
            engine = stack.enter_context(NativeEngine(
                args.worker, model, name, **CONFIG))
            if engine.backend != name:
                raise RuntimeError(f"expected {name}, got {engine.backend}")
            engines[name] = engine
        reference = teacher_forced(engines["cuda"], samples)
        for key in BACKENDS[1:]:
            report["agreement"][key] = agreement(reference, teacher_forced(engines[key], samples))
        for batch, length in ((1, 64), (4, 32)):
            name = f"{batch}x{length}"
            prompts = [tokens[:length] for tokens in samples[:batch]]
            report["workloads"][name] = benchmark(engines, prompts, name, args.repeats)
        for key, engine in engines.items():
            stats = engine.stats()
            if stats["live_sequences"] or stats["kv_live_blocks"]:
                raise RuntimeError(f"{key} retained live KV pages")
            report["memory"][key] = {field: stats[field] for field in (
                "device_weight_bytes", "weight_uploaded_bytes", "kv_reserved_bytes",
                "peak_kv_bytes", "device_workspace_bytes")}
        for key in BACKENDS[1:]:
            for field in ("device_weight_bytes", "weight_uploaded_bytes", "kv_reserved_bytes",
                          "peak_kv_bytes"):
                if 2 * report["memory"][key][field] != report["memory"]["cuda"][field]:
                    raise RuntimeError(f"{key} unexpected {field}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for workload in report["workloads"].values():
        del workload["trials"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
