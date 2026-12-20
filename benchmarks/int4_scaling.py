"""Fit per-projection CPU teams on one text and verify on six held-out texts."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import median
import subprocess

from int4_deploy import SOURCE, write
from int4_warmup import percentile

TEAMS = (1, 2, 4, 6, 8, 9, 12, 16)
GROUPS = ("qkv", "o", "gate_up", "down", "head")
CAPS = (9, 9, 24, 9, 768)  # SmolLM2-135M, 64 columns per tile
BASE = (6, 6, 9, 9, 16)
MODES = ("baseline", "serial", "selected")


def read(path):
    with path.open(encoding="ascii") as file:
        return list(csv.DictReader(file))


def choose(costs):
    # Prefer fewer participants when the measured difference is below 3%.
    limit = min(costs.values()) * 1.03
    return min(n for n, time in costs.items() if time <= limit)


def fit(folder):
    data = read(folder / "scan.csv")
    expected = [(i, j, TEAMS[(i+3*j) % 8], group)
                for i in range(8) for j in range(8) for group in GROUPS]
    if [(int(r["round"]), int(r["slot"]), int(r["requested"]), r["group"])
            for r in data] != expected:
        raise ValueError("invalid scan order or missing measurement")
    breakdown = {}
    for r in data:
        group = r["group"]
        n = min(int(r["requested"]), CAPS[GROUPS.index(group)])
        size = int(r["bytes"])
        delay = int(r["dispatch_ns"])
        if (int(r["actual"]) != n or int(r["steps"]) != 8 or
                int(r["calls"]) != (8 if group == "head" else 240) or
                int(r["ns"]) <= 0 or size <= 0 or breakdown.setdefault(group, size) != size or
                delay < 0 or (delay == 0) != (n == 1)):
            raise ValueError("invalid team, projection or dispatch counters")
    if sum(breakdown.values()) != 98205696:
        raise ValueError("expected the G64 mid-budget checkpoint")
    table, picked = [], []
    for group, cap, base in zip(GROUPS, CAPS, BASE):
        rows = [r for r in data if r["group"] == group]
        # Keep the requested sweep visible. Merge repeated capped teams within
        # each round before comparing effective teams across rounds.
        costs = {}
        for n in sorted({int(r["actual"]) for r in rows}):
            by_round = [median(int(r["ns"])/8 for r in rows
                               if int(r["actual"]) == n and int(r["round"]) == i)
                        for i in range(8)]
            costs[n] = median(by_round)
        selected = choose(costs)
        picked.append(dict(group=group, baseline=base, selected=selected,
                           baseline_us=round(costs[base]/1000, 3),
                           selected_us=round(costs[selected]/1000, 3),
                           speedup=round(costs[base]/costs[selected], 4)))
        for requested in TEAMS:
            sample = [r for r in rows if int(r["requested"]) == requested]
            n = min(cap, requested)
            ns = median(int(r["ns"])/8 for r in sample)
            dispatch = median(int(r["dispatch_ns"])/int(r["calls"]) for r in sample)
            calls = int(sample[0]["calls"])//8
            table.append(dict(group=group, requested=requested, actual=n,
                              bytes_per_token=breakdown[group], us_per_token=round(ns/1000, 3),
                              us_per_call=round(ns/calls/1000, 3),
                              last_worker_us=round(dispatch/1000, 3),
                              effective_GB_s=round(breakdown[group]/ns, 3),
                              speedup_vs_one=round(costs[1]/ns, 4)))
    write(folder / "projections.csv", table)
    write(folder / "teams.csv", picked)
    return tuple(r["selected"] for r in picked)


def evaluate(folder, selected, repeat=False):
    data = read(folder / ("repeat.csv" if repeat else "decode.csv"))
    expected = [(trial, slot, mode, step)
                for trial, order in enumerate(itertools.permutations(MODES))
                for slot, mode in enumerate(order) for step in range(64)]
    if [(int(r["trial"]), int(r["slot"]), r["mode"], int(r["step"])) for r in data] != expected:
        raise ValueError("incomplete held-out comparison")
    if any(int(r["identical_logits"]) != 49152 or int(r["ns"]) <= 0 for r in data):
        raise ValueError("invalid logits or latency")
    if tuple(map(int, (folder / "selected.txt").read_text().split())) != selected:
        raise ValueError("selection differs from measured teams")
    rows = []
    for mode in MODES:
        times = [int(r["ns"])/1e6 for r in data if r["mode"] == mode]
        out = dict(mode=mode, tokens=len(times), median_ms=round(median(times), 3),
                   p95_ms=round(percentile(times, .95), 3), p99_ms=round(percentile(times, .99), 3),
                   tok_s=round(1000*len(times)/sum(times), 3))
        for i in range(6):
            out[f"text_{i+1}_tok_s"] = round(64000/sum(times[i*64:(i+1)*64]), 3)
        rows.append(out)
    write(folder / ("repeat_summary.csv" if repeat else "summary.csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reuse-scan", action="store_true")
    parser.add_argument("--repeat", action="store_true", help="repeat holdout with frozen selection")
    args = parser.parse_args()
    if bool(args.bench) != bool(args.model) or (args.reuse_scan and not args.bench):
        parser.error("measurement needs --bench and --model")
    if args.bench:
        args.folder.mkdir(parents=True, exist_ok=True)
        cmd = [args.bench, args.model, SOURCE / "samples.txt"]
        if not args.reuse_scan and not args.repeat:
            (args.folder / "scan.csv").write_bytes(subprocess.check_output(cmd, timeout=900))
    selected = fit(args.folder)
    print("selected", *selected, flush=True)
    if args.repeat:
        evaluate(args.folder, selected)
    if args.bench:
        raw = subprocess.check_output([*cmd, *map(str, selected)], timeout=900)
        (args.folder / ("repeat.csv" if args.repeat else "decode.csv")).write_bytes(raw)
        if not args.repeat:
            (args.folder / "selected.txt").write_text(" ".join(map(str, selected))+"\n", encoding="ascii")
    evaluate(args.folder, selected, args.repeat)
