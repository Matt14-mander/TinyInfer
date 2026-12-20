"""Compare MPFQ0004 eager, first-use and prefetched first-use validation."""
import argparse
import csv
import itertools
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

from int4_mmap import FIELDS, SOURCE, prepare, write

MODES = ("eager", "demand", "prefetch")
ORDERS = tuple(itertools.permutations(MODES))
COUNTERS = (*FIELDS, "load_peak", "load_major")


def measure(args, path):
    samples = SOURCE / "samples.txt"
    linux = sys.platform.startswith("linux")
    runs = []
    with path.open("rb", buffering=0) as f:
        for cache in (("cold", "warm") if linux else ("warm",)):
            for trial, order in enumerate(ORDERS):
                for slot, mode in enumerate(order):
                    pages, count = prepare(f, cache == "cold")
                    line = subprocess.check_output([args.bench, "startup", path, samples, mode], text=True)
                    values = line.strip().split(",")
                    if len(values) != len(COUNTERS):
                        raise RuntimeError("bad measurement")
                    row = dict(zip(COUNTERS, values))
                    if linux:
                        row["private"] = ""
                    else:
                        row["major"] = row["load_major"] = ""
                    runs.append(dict(cache=cache, trial=trial, slot=slot, mode=mode,
                                     resident=pages, pages=count, **row))
            write(args.out / "startup.csv", runs)
            print(cache, "complete", flush=True)
    checks = []
    for mode in MODES:
        result = subprocess.check_output([args.bench, "verify-segments", args.reference,
                                          path, samples, mode], text=True)
        for name, steps, vocab in csv.reader(result.splitlines()):
            checks.append(dict(mode=mode, text=name, identical_positions=steps, vocab=vocab))
        write(args.out / "logits.csv", checks)
        print(mode, "verified", flush=True)


def summarize(folder):
    def read(name):
        with (folder / name).open(encoding="ascii") as f:
            return list(csv.DictReader(f))

    runs, checks = read("startup.csv"), read("logits.csv")
    texts = [s.split()[1] for s in (SOURCE / "samples.txt").read_text().splitlines()
             if s.startswith("text ")]
    if ([(r["mode"], r["text"]) for r in checks] != list(itertools.product(MODES, texts)) or
            any((r["identical_positions"], r["vocab"]) != ("65", "49152") for r in checks)):
        raise ValueError("missing or misaligned logits")
    if len({r["token"] for r in runs}) != 1:
        raise ValueError("inconsistent first token")
    linux = bool(runs[0]["pages"])
    caches = ("cold", "warm") if linux else ("warm",)
    expected = [(c, i, j, m) for c in caches for i, order in enumerate(ORDERS)
                for j, m in enumerate(order)]
    if [(r["cache"], int(r["trial"]), int(r["slot"]), r["mode"]) for r in runs] != expected:
        raise ValueError("incomplete startup trials")
    for r in runs:
        if linux and (int(r["pages"]) <= 0 or int(r["resident"]) !=
                      (0 if r["cache"] == "cold" else int(r["pages"]))):
            raise ValueError("cache state mismatch")
        if (not math.isclose(float(r["total_ms"]), float(r["load_ms"])+float(r["prefill_ms"]), rel_tol=1e-8)
                or int(r["load_peak"]) > int(r["peak"]) or int(r["peak"]) <= 0):
            raise ValueError("inconsistent timing or peak")
        for key in COUNTERS:
            if (linux and key == "private") or (not linux and key in ("major", "load_major")):
                continue
            if not math.isfinite(float(r[key])) or float(r[key]) < 0:
                raise ValueError("bad counter")
    summary = []
    for cache, mode in itertools.product(caches, MODES):
        group = [r for r in runs if r["cache"] == cache and r["mode"] == mode]
        row = dict(cache=cache, mode=mode)
        for field in COUNTERS:
            if field in ("private", "token"):
                continue
            scale = 2**20 if field in ("peak", "load_peak") else 1
            row[field + ("_MiB" if scale > 1 else "")] = (
                round(statistics.median(float(r[field]) for r in group)/scale, 3)
                if group[0][field] else "")
        row["max_total_ms"] = round(max(float(r["total_ms"]) for r in group), 3)
        if linux:
            row["first_major"] = statistics.median(int(r["major"])-int(r["load_major"]) for r in group)
            if any(int(r["major"]) < int(r["load_major"]) for r in group):
                raise ValueError("invalid major faults")
        demand = [r for r in runs if r["cache"] == cache and r["mode"] == "demand"]
        row["wins_vs_demand"] = sum(float(x["total_ms"]) < float(y["total_ms"])
                                    for x, y in zip(group, demand))
        summary.append(row)
    write(folder / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--reference", type=Path, help="matching MPFQ0003")
    parser.add_argument("--model", type=Path, help="segmented MPFQ0004")
    args = parser.parse_args()
    if args.bench or args.reference or args.model:
        if not (args.bench and args.reference and args.model):
            parser.error("need --bench, --reference and --model")
        args.out.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("linux"):
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / "model.mpfq"
                shutil.copyfile(args.model, local)
                with local.open("rb") as f:
                    os.fsync(f.fileno())
                measure(args, local)
        else:
            measure(args, args.model)
    summarize(args.out)
