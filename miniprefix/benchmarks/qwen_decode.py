"""Check Qwen2 logits and time CUDA Graph decode with one resident worker at a time."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import time

import numpy as np

from miniprefix.benchmarks.cuda_decode_graphs import trial
from miniprefix.benchmarks.cuda_precision import BACKENDS, OUTPUT_TOKENS, agreement, sha256
from miniprefix.bindings.python.client import NativeEngine


def free_mib():
    # Device-wide snapshot only. WDDM may change residency during a run.
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def check_logits(engine, reference):
    tokens = reference["tokens"].tolist()
    start = 0
    rows = []
    for position in reference["positions"].tolist():
        rows.append(engine.forward("check", tokens[start:position + 1]))
        start = position + 1
    engine.release("check")
    actual = np.asarray(rows, dtype=np.float64)
    expected = reference["logits"].astype(np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise AssertionError("invalid native logits")
    result = agreement(expected, actual)
    if engine.backend == "cuda":
        if result["top1_matches"] != len(rows) or not np.allclose(actual, expected, atol=2e-3, rtol=2e-4):
            raise AssertionError(f"FP32 disagrees with Transformers: {result}")
    return result


def measure(engine, prompt, batch, repeats):
    prompts = [prompt] * batch
    for i in range(2):
        trial(engine, prompts, f"warm-{batch}-{i}")
    before = engine.graph_stats()
    baseline = engine.stats()
    measurements = [trial(engine, prompts, f"run-{batch}-{i}") for i in range(repeats)]
    launches = engine.graph_stats()["launches"] - before["launches"]
    stats = engine.stats()
    if launches != repeats * (OUTPUT_TOKENS - 1) or engine.graph_stats()["captures"] != before["captures"]:
        raise AssertionError("expected one replay per measured decode step")
    if (stats["live_sequences"] or stats["kv_live_blocks"]
            or stats["logits_downloaded_bytes"] != baseline["logits_downloaded_bytes"]):
        raise AssertionError("KV leak or unexpected logits download")
    # Each step produces one token per request. Exclude prefill and its first token.
    steps = [median(row["tpot_ms"]) for row in measurements]
    return dict(tpot_ms=median(steps), decode_tok_s=batch * 1000 / median(steps),
                ttft_ms=median(median(row["ttft_ms"]) for row in measurements),
                graph_launches=launches, trials=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    manifest = json.loads((args.model_dir / "manifest.json").read_text(encoding="utf-8"))
    reference = np.load(args.reference, allow_pickle=False)
    if str(reference["source_sha256"]) != manifest["source"]["model.safetensors"]:
        parser.error("reference belongs to another checkpoint")
    prompt = reference["prompt"].tolist()
    config = dict(context=128, batch_size=4, chunk_size=64, token_budget=256,
                  block_tokens=16, kv_blocks=32, prefix_cache_blocks=0, cuda_graphs=True)
    report = dict(manifest=manifest, worker_sha256=sha256(args.worker), config=config,
                  prompt_tokens=len(prompt), output_tokens=OUTPUT_TOKENS, warmups=2,
                  repeats=args.repeats, results={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in args.backends:
        result = dict(free_before_mib=free_mib())
        print(name, "loading", result, flush=True)
        start = time.perf_counter()
        with NativeEngine(args.worker, args.model_dir / "model.mpf", name, **config) as engine:
            if engine.backend != name:
                raise AssertionError("backend mismatch")
            result["load_seconds"] = time.perf_counter() - start
            result["agreement"] = check_logits(engine, reference)
            result["free_loaded_mib"] = free_mib()
            print(name, result, flush=True)
            for batch in (1, 4):
                row = measure(engine, prompt, batch, args.repeats)
                result[str(batch)] = row
                print(name, batch, "TPOT ms", round(row["tpot_ms"], 3),
                      "decode tok/s", round(row["decode_tok_s"], 2), flush=True)
            result["stats"] = engine.stats()
        report["results"][name] = result
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
