"""Validate and summarize the SmolLM2-135M G64 W8A8 projection sweeps."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

SHAPES = {
    "qkv": (576, (576, 192, 192)),
    "o": (576, (576,)),
    "gate_up": (576, (1536, 1536)),
    "down": (1536, (576,)),
    "head": (576, (49152,)),
}
PAGED = [(2, 2), (4, 16), (8, 64), (8, 128), (16, 256), (8, 512), (8, 1024)]
THREADS = (1, 2, 4, 8)


def work(rows, k, widths):
    """One layer, ideal compulsory bytes. Shared activations counted once."""
    n = sum(widths)
    groups = (k + 63) // 64
    weights = n * (k + 4 * groups)
    activations = rows * (k + 4 * groups)
    output = 4 * rows * n
    return 2 * rows * k * n, weights, activations, output


def expected(paged):
    for stage in SHAPES:
        if paged:
            for b, tokens in PAGED:
                yield "paged", stage, b if stage == "head" else tokens, b, tokens
        else:
            for power in range(6 if stage == "head" else 11):
                for mode in ("reuse", "flushed"):
                    yield mode, stage, 2**power, 0, 0


def validate(row):
    mode, stage = row["mode"], row["stage"]
    m, b, tokens, layers, k, threads, trial, ns, total = (
        int(row[key]) for key in ("rows", "batch", "tokens", "layers", "k", "threads",
                                  "trial", "ns", "prefill_ns"))
    widths = tuple(map(int, row["widths"].split("+")))
    active = tuple(map(int, row["active"].split("+")))
    if SHAPES.get(stage) != (k, widths) or threads not in THREADS or row["identical"] != "1":
        raise ValueError("invalid projection shape, threads or logits")
    paged = mode == "paged"
    if (mode, stage, m, b, tokens) not in expected(paged):
        raise ValueError("unexpected projection rows or mode")
    if layers != (30 if paged and stage != "head" else 1) or ns <= 0 or trial < 0:
        raise ValueError("invalid layer count or timing")
    if (paged and total < ns) or (not paged and total != 0):
        raise ValueError("invalid Prefill duration")
    # Production Fixed pools keep matrices below 512 KiB (FP32 equivalent)
    # on the caller. Explicit microbenchmark teams bypass that heuristic.
    teams = tuple(1 if paged and k*n*4 < 512*1024 else min(threads, (n+63)//64)
                  for n in widths)
    if active != teams:
        raise ValueError("incorrect projection team")
    return (mode, stage, m, b, tokens, threads), trial, ns, total


def summarize(rows, repeats, paged):
    if repeats < 1:
        raise ValueError("positive repeats required")
    groups = defaultdict(dict)
    bursts = defaultdict(dict)
    for row in rows:
        key, trial, ns, total = validate(row)
        if trial >= repeats or trial in groups[key]:
            raise ValueError("duplicate or out-of-range trial")
        groups[key][trial] = ns
        if paged:
            _, stage, _, b, tokens, threads = key
            burst = bursts[b, tokens, threads, trial]
            burst[stage] = ns
            if burst.setdefault("total", total) != total:
                raise ValueError("inconsistent burst")
    keys = [(*shape, t) for shape in expected(paged) for t in THREADS]
    if groups.keys() != set(keys) or any(len(v) != repeats for v in groups.values()):
        raise ValueError("incomplete sweep")
    for burst in bursts.values():
        if sum(burst[s] for s in SHAPES) > burst["total"]:
            raise ValueError("overlapping projection durations")
    times = {key: median(samples.values()) for key, samples in groups.items()}
    for key in keys:
        mode, stage, m, b, tokens, threads = key
        k, widths = SHAPES[stage]
        layers = 30 if paged and stage != "head" else 1
        ops, weights, x, y = work(m, k, widths)
        traffic = weights + x + y
        ns = times[key]
        speed = times[(*key[:-1], 1)] / ns
        item = dict(mode=mode, stage=stage, rows=m, batch=b, tokens=tokens, threads=threads,
                    repeats=repeats, layers=layers, weight_bytes=weights, activation_bytes=x,
                    output_bytes=y, ops_per_layer=ops, ops_per_byte=ops/traffic,
                    median_us_per_layer=ns/layers/1000, stage_ms=ns/1e6,
                    effective_GB_s=traffic*layers/ns, GOP_s=ops*layers/ns,
                    speedup=speed, efficiency=speed/threads)
        if paged:
            trials = [bursts[b, tokens, threads, i] for i in range(repeats)]
            item["prefill_ms"] = median(r["total"] for r in trials)/1e6
            item["prefill_tok_s"] = 1000*tokens/item["prefill_ms"]
            item["projection_share"] = median(sum(r[s] for s in SHAPES)/r["total"] for r in trials)
        else:
            cold = groups[("flushed", *key[1:])]
            warm = groups[("reuse", *key[1:])]
            item["paired_flush_over_reuse"] = median(cold[i]/warm[i] for i in range(repeats))
        yield item


def report(path, repeats, paged):
    with path.open(newline="") as f:
        result = list(summarize(csv.DictReader(f), repeats, paged))
    with path.with_suffix(".summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("repeats", type=int)
    parser.add_argument("--paged", action="store_true")
    args = parser.parse_args()
    report(args.csv, args.repeats, args.paged)
