"""Burst serving baseline for SmolLM2-135M-Instruct W8A8."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from miniprefix.bindings.python.client import NativeEngine

ROOT = Path(__file__).resolve().parents[2]
SLOTS = (1, 2, 4)
KV = 96 * 30 * 2 * 192 * 4
N, OUTPUT = 8, 12


def burst(worker, model, slots, prompts, trial):
    with NativeEngine(worker, model, "cpu-w8a8", context=96, batch_size=4, token_budget=32,
                      chunk_size=16, dense_kv_bytes=slots*KV) as engine:
        engine.submit("warm", prompts[0], 3, None)
        if len(list(engine.events())) != 3:
            raise RuntimeError("warmup failed")
        records = [dict(tokens=[], events=[]) for _ in prompts]
        start = perf_counter_ns()
        for i, prompt in enumerate(prompts):
            records[i]["submit"] = perf_counter_ns()-start
            engine.submit(str(i), prompt, OUTPUT, None)
        admitted = 0
        for _ in range(N*(OUTPUT+2)):
            before = perf_counter_ns()-start
            events = engine.step()
            current = N-engine.lifecycle_stats()["waiting"]
            for i in range(admitted,current):
                records[i]["admit_step"] = before
            admitted = current
            for event in events:
                record = records[int(event["request_id"])]
                record["tokens"].append(event["token_id"])
                record["events"].append(event["received_ns"]-start)
                if event["finish_reason"] != ("length" if len(record["tokens"]) == OUTPUT else None):
                    raise RuntimeError(event)
            if not engine.pending:
                break
        stats = engine.stats()
        if engine.pending or any(stats[k] for k in ("live_sequences","kv_reserved_bytes","live_kv_bytes")):
            raise RuntimeError("stalled or leaked KV")
        return dict(trial=trial, slots=slots, peak=stats["peak_kv_bytes"], requests=records)


def summarize(runs, *additional):
    rotation = [(i, SLOTS[(i+j)%3]) for i in range(3) for j in range(3)]
    if any([(r["trial"], r["slots"]) for r in group] != rotation for group in (runs, *additional)):
        raise ValueError("incomplete rotation")
    runs = [r for group in (runs, *additional) for r in group]
    ref = [r["tokens"] for r in runs[0]["requests"]]
    for slots in SLOTS:
        ttft, queue, intervals = [], [], []
        elapsed = 0
        for run in runs:
            if run["slots"] != slots:
                continue
            rows = run["requests"]
            if len(rows) != N or run["peak"] != slots*KV or [r["tokens"] for r in rows] != ref:
                raise ValueError("unexpected budget, output or request count")
            elapsed += max(r["events"][-1] for r in rows)
            for r in rows:
                t = r["events"]
                if (len(t) != OUTPUT or len(r["tokens"]) != OUTPUT or
                        any(type(x) is not int or not 0 <= x < 49152 for x in r["tokens"]) or
                        not 0 <= r["submit"] <= r["admit_step"] < t[0] or
                        any(a >= b for a,b in zip(t,t[1:]))):
                    raise ValueError("invalid token record")
                ttft.append((t[0]-r["submit"])/1e6)
                queue.append((r["admit_step"]-r["submit"])/1e6)
                intervals.extend((b-a)/1e6 for a,b in zip(t,t[1:]))
        def pct(values, p):
            return sorted(values)[math.ceil(len(values)*p)-1]
        rate = len(ttft)*1e9/elapsed
        yield dict(slots=slots, peak_mib=slots*KV/2**20, requests=len(ttft),
                   req_s=rate, tok_s=rate*OUTPUT, queue_mean_ms=mean(queue),
                   ttft_p50_ms=pct(ttft,.5), ttft_p95_ms=pct(ttft,.95),
                   tpot_ms=mean(intervals), itl_p95_ms=pct(intervals,.95), itl_p99_ms=pct(intervals,.99))


def measure(worker, model, prompts, reference=None):
    workers = {"candidate": worker}
    if reference:
        workers["reference"] = reference
    runs = {name: [] for name in workers}
    for trial in range(3):
        for j in range(3):
            slots = SLOTS[(trial+j)%3]
            # Alternate which binary runs first for adjacent pairs.
            order = reversed(workers) if (trial+j)%2 else iter(workers)
            for name in order:
                runs[name].append(burst(workers[name], model, slots, prompts, trial))
            if reference:
                def ids(name):
                    return [r["tokens"] for r in runs[name][-1]["requests"]]
                if ids("candidate") != ids("reference"):
                    raise ValueError("worker outputs differ")
    return runs


def report(folder, runs=None):
    path = folder/"runs.json"
    if runs is not None:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(runs, indent=2)+"\n")
    results = list(summarize(json.loads(path.read_text())))
    with (folder/"summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--model")
    parser.add_argument("--reference-worker")
    args = parser.parse_args()
    if bool(args.worker) != bool(args.model):
        parser.error("provide worker and model together")
    if args.reference_worker and not args.worker:
        parser.error("--reference-worker requires --worker and --model")
    if args.worker:
        source = ROOT/"docs/benchmarks/int4-objective/samples.txt"
        prompts = [list(map(int,line.split()[2:34])) for line in source.read_text().splitlines()
                   if line.startswith("text ")][:N]
        for name, runs in measure(args.worker, args.model, prompts, args.reference_worker).items():
            report(args.folder/name if args.reference_worker else args.folder, runs)
    else:
        report(args.folder)
