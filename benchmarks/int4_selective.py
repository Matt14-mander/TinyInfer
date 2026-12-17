"""Offline sensitivity selection for the frozen SmolLM2-135M experiment."""
import argparse
import csv
import itertools
import math
from pathlib import Path
import statistics
import tempfile

import int4_quality as quality

KINDS = ("q", "k", "v", "o", "up", "gate", "down")
HEAD = (-1, "head")
LAYERS = 30
CAP = 98205696  # P10.6.1 G32 Head packed bytes, including scales
ORDER = ("w8a8", "g64", "pinned", "g32_head", "selected", "g64_head")


def knapsack(items, budget):
    """Maximize additive KL scores by exact byte cost. Keep the cheaper tie."""
    if budget < 0:
        raise ValueError("budget below mandatory weights")
    states = {0: (0.0, ())}
    for key, cost, score in items:
        if cost <= 0 or not math.isfinite(score) or score < 0:
            raise ValueError("invalid projection cost or score")
        for used, (value, chosen) in list(states.items()):
            total = used + cost
            if total <= budget and (total not in states or states[total][0] < value + score):
                states[total] = (value + score, chosen + (key,))
    used = max(states, key=lambda n: (states[n][0], -n))
    return used, states[used][1]


def write(path, records):
    with path.open("w", encoding="ascii", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def select(folder, cap=CAP):
    raw = quality.read(folder / "probe.csv")
    size, = {int(r["base_bytes"]) for r in raw}
    group, = {int(r["group"]) for r in raw}
    keys = [HEAD] + list(itertools.product(range(LAYERS), (*KINDS, "layer")))
    count = len((folder / "tokens.txt").read_text(encoding="ascii").splitlines())
    if not count or size <= 0 or group not in (32,64,128):
        raise ValueError("invalid calibration metadata")
    rows = quality.index(raw, ("layer", "projection", "sample"),
                         ((str(l), k, str(i)) for l, k in keys for i in range(count)))
    scores = {}
    for l, k in keys:
        values = [rows[str(l), k, str(i)] for i in range(count)]
        cost, = {int(v["extra_bytes"]) for v in values}
        kl = statistics.mean(quality.finite(v["kl"]) for v in values)
        rmse = math.sqrt(statistics.mean(quality.finite(v["rmse"])**2 for v in values))
        scores[l, k] = dict(layer=l, projection=k, extra_bytes=cost, kl=kl, rmse=rmse)
    for l in range(LAYERS):
        if sum(scores[l, k]["extra_bytes"] for k in KINDS) != scores[l, "layer"]["extra_bytes"]:
            raise ValueError("inconsistent layer cost")
    items = [(key, v["extra_bytes"], v["kl"]) for key, v in scores.items() if key[1] != "layer"]
    results = {}
    for name, pin in (("selected", False), ("pinned", True)):
        required = scores[HEAD]["extra_bytes"] if pin else 0
        if pin and cap < size + required:
            continue
        used, chosen = knapsack(items[1:] if pin else items, cap - size - required)
        selected = set(chosen)
        if pin:
            selected.add(HEAD)
        results[name] = size + required + used
        for key, record in scores.items():
            record[name] = int(key in selected) if key[1] != "layer" else ""
        with (folder / (name + ".plan")).open("w", encoding="ascii", newline="\n") as stream:
            print(group, LAYERS, cap, int(HEAD in selected), file=stream)
            for layer, kind in sorted(selected - {HEAD}):
                print(layer, KINDS.index(kind), file=stream)
        print(name, "matrices", len(selected), "packed", results[name], "cap", cap, flush=True)
    write(folder / "sensitivity.csv", list(scores.values()))
    summary = []
    for kind in KINDS:
        subset = [scores[i, kind] for i in range(LAYERS)]
        summary.append(dict(projection=kind, mean_kl=statistics.mean(r["kl"] for r in subset),
                            mean_kl_per_MiB=statistics.mean(r["kl"]*2**20/r["extra_bytes"] for r in subset),
                            selected=sum(r["selected"] for r in subset), pinned=sum(r["pinned"] for r in subset) if "pinned" in results else ""))
    write(folder / "projections.csv", summary)
    return results


def finalists(folder):
    modes = ("w8a8", "g32_head", "g32_selected", "g64_pinned")
    times = quality.index(quality.read(folder / "finalists.csv"), ("text", "trial", "mode"),
                          itertools.product(quality.TEXTS, map(str, range(4)), modes))
    runs = {mode: [] for mode in modes}
    for text, trial in itertools.product(quality.TEXTS, map(str, range(4))):
        for i, mode in enumerate(modes):
            row = times[text, trial, mode]
            value = quality.finite(row["decode_ms"])
            if value <= 0 or (int(row["slot"]) + int(trial)) % 4 != i:
                raise ValueError("invalid finalist measurement")
            runs[mode].append(value)
    summary = []
    for mode, values in runs.items():
        ms = statistics.median(values)
        entry = dict(mode=mode, decode_ms=ms, tok_s=1000/ms)
        for base in modes[:2]:
            ratios = [b/t for b, t in zip(runs[base], values)]
            entry["speedup_vs_" + base] = statistics.median(ratios)
            entry["wins_vs_" + base] = sum(r > 1 for r in ratios)
        summary.append(entry)
    write(folder / "timing.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--cap", type=int, default=CAP)
    parser.add_argument("--plan-only", action="store_true", help="select without model evaluation")
    args = parser.parse_args()
    folder = args.folder
    group, = {int(r["group"]) for r in quality.read(folder / "probe.csv")}
    if group not in (32,64):
        raise ValueError("expected G32 or G64 calibration")
    order = ORDER if group == 64 else ("w8a8", "g32", "selected", "g32_head")
    if args.plan_only or args.exe:
        expected = select(folder, args.cap)
    else:
        # Re-analysis must not overwrite a previously measured plan.
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for filename in ("probe.csv", "tokens.txt"):
                (dest / filename).write_bytes((folder / filename).read_bytes())
            expected = select(dest, args.cap)
            for name in expected:
                filename = name + ".plan"
                if (dest / filename).read_text() != (folder / filename).read_text():
                    raise ValueError("calibration or budget no longer matches the measured plan")
    if args.plan_only:
        return
    if "pinned" not in expected:
        order = tuple(name for name in order if name != "pinned")
    if args.exe:
        plans = {name: folder / (name + ".plan") for name in expected}
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            quality.measure(args.exe, args.model, Path(tmp), order, plans)
            quality.combine(Path(tmp), folder, order)
    for m in quality.read(folder / "memory.csv"):
        if m["mode"] in expected and int(m["packed_bytes"]) != expected[m["mode"]]:
            raise ValueError("actual packed bytes differ from plan")
    quality.summarize(args.model, folder, order)
    if (folder / "finalists.csv").exists():
        finalists(folder)


if __name__ == "__main__":
    main()
