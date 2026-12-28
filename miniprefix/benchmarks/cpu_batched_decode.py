"""Paired W8A8 worker decode, excluding prefill and diagnostics."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from miniprefix.benchmarks.dense_recheck import NativeEngine, ROOT, pin


def burst(engine, prompts, trial, steps):
    size = len(prompts)
    before = engine.decode_batch_stats()
    ids = [f"{size}-{trial}-{i}" for i in range(size)]
    for name, prompt in zip(ids, prompts):
        engine.submit(name, prompt, steps + 1, None)
    elapsed = 0
    tokens = []
    for step in range(steps + 1):
        start = perf_counter_ns()
        events = engine.step()
        duration = perf_counter_ns() - start
        stats = engine.last_step_stats()
        if step:
            elapsed += duration
        if (stats["decode_tokens"] != (size if step else 0)
                or stats["prefill_tokens"] != (0 if step else 16 * size)
                or [e["request_id"] for e in events] != ids
                or any(e["token_id"] is None or e["finish_reason"] !=
                       ("length" if step == steps else None) for e in events)):
            raise RuntimeError((step, stats, events))
        tokens.extend(e["token_id"] for e in events)
    after = engine.decode_batch_stats()
    batches = steps if size > 1 else 0
    if (engine.pending or after["fallbacks"] != before["fallbacks"]
            or after["batches"] - before["batches"] != batches
            or after["rows"] - before["rows"] != batches * size
            or engine.stats()["kv_live_blocks"]):
        raise RuntimeError((before, after))
    return tokens, elapsed


def run(args):
    texts = [list(map(int, line.split()[2:18])) for line in
             (ROOT / "docs/benchmarks/int4-objective/samples.txt").read_text().splitlines()
             if line.startswith("text ")]
    with ExitStack() as stack:
        workers = {}
        for name, path in ((args.reference_name, args.reference), (args.worker_name, args.worker)):
            engine = stack.enter_context(NativeEngine(path, args.model, "cpu-w8a8-paged",
                                                       context=96, batch_size=16,
                                                       token_budget=256, chunk_size=16))
            pin(engine.process, args.mask)
            workers[name] = engine
        sizes = [1, 2, 4, 8, 16]
        for trial in range(-1, args.trials):
            for size in sizes[trial:] + sizes[:trial]:
                prompts = [texts[i % len(texts)] for i in range(size)]
                expected = None
                steps = args.steps if trial >= 0 else 2
                for name in (reversed(workers) if trial % 2 else workers):
                    tokens, ns = burst(workers[name], prompts, trial, steps)
                    if expected is not None and tokens != expected:
                        raise RuntimeError("different generated tokens")
                    expected = tokens
                    if trial >= 0:
                        # Logical weight demand and ideal single sweep, not IMC counters.
                        yield dict(mask=hex(args.mask), trial=trial, batch=size, worker=name,
                                   steps=steps, decode_ns=ns, tokens_s=size*steps*1e9/ns,
                                   tpot_ms=ns/steps/1e6, weight_bytes=args.weight_bytes,
                                   effective_GB_s=args.weight_bytes*size*steps/ns,
                                   sweep_GB_s=args.weight_bytes*steps/ns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "worker", "model", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--reference-name", default="serial")
    parser.add_argument("--worker-name", default="gemm")
    parser.add_argument("--mask", type=lambda s: int(s, 0), default=0x55)
    parser.add_argument("--weight-bytes", type=int, required=True)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.reference_name == args.worker_name:
        parser.error("worker labels must be distinct")
    if args.weight_bytes <= 0 or args.trials < 1 or not 1 <= args.steps <= 79:
        parser.error("positive bytes and trials, 1..79 decode steps required")
    rows = list(run(args))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
