"""Balanced fresh-process TTFT and uninterrupted Decode for MPFQ0004."""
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
import time

from int4_prefetch import COUNTERS, SOURCE, prepare, write

MODES = ("prefetch", "async", "adaptive")
ORDERS = tuple(itertools.permutations(MODES))
TRIALS = 102
FIELDS = (*COUNTERS, "validated", "waits", "wait_ns", "window", "peak_window")


def startup(args, model, orders, trials, extra=()):
    samples = SOURCE / "samples.txt"
    linux = sys.platform.startswith("linux")
    cache = "cold" if linux else "warm"
    rows = []
    with model.open("rb", buffering=0) as file:
        for trial in range(trials):
            for slot, mode in enumerate(orders[trial % len(orders)]):
                for attempt in range(5):
                    try:
                        pages, count = prepare(file, linux)
                        break
                    except RuntimeError:
                        if attempt == 4:
                            raise
                        time.sleep(.1)
                line = subprocess.check_output([args.bench, "warmup", model, samples, mode],
                                               timeout=60, text=True)
                values = line.strip().split(",")
                fields = FIELDS + extra if mode == "cost" else FIELDS
                if len(values) != len(fields):
                    raise ValueError("unexpected measurement")
                counters = dict.fromkeys(extra, "0")
                counters.update(zip(fields, values))
                if linux:
                    counters["private"] = ""
                else:
                    counters["major"] = counters["load_major"] = ""
                rows.append(dict(cache=cache, trial=trial, slot=slot, mode=mode,
                                 resident=pages, pages=count, **counters))
            if (trial+1) % len(orders) == 0 or trial+1 == trials:
                write(args.out / "startup.csv", rows)
                print(cache, trial+1, flush=True)


def measure(args, model):
    startup(args, model, ORDERS, TRIALS)
    samples = SOURCE / "samples.txt"
    print("continuous Decode", flush=True)
    raw = subprocess.check_output([args.bench, "continuous", model, samples], text=True, timeout=600)
    write(args.out / "decode.csv", [dict(trial=t, slot=s, mode=m, step=i, ms=v)
                                   for t, s, m, i, v in csv.reader(raw.splitlines())])
    verify(args, model, MODES)


def verify(args, model, modes):
    samples = SOURCE / "samples.txt"
    checks = []
    for mode in modes:
        result = subprocess.check_output([args.bench, "verify-segments", args.reference,
                                          model, samples, mode], text=True, timeout=600)
        for name, steps, vocab in csv.reader(result.splitlines()):
            checks.append(dict(mode=mode, text=name, identical_positions=steps, vocab=vocab))
        write(args.out / "logits.csv", checks)
        print(mode, "verified", flush=True)


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values)*fraction)-1]


def summarize(folder):
    def read(name):
        with (folder / name).open(encoding="ascii") as f:
            return list(csv.DictReader(f))
    runs, steps, checks = read("startup.csv"), read("decode.csv"), read("logits.csv")
    texts = [s.split()[1] for s in (SOURCE/"samples.txt").read_text().splitlines() if s.startswith("text ")]
    if ([(r["mode"], r["text"]) for r in checks] != list(itertools.product(MODES, texts)) or
            any((r["identical_positions"], r["vocab"]) != ("65", "49152") for r in checks)):
        raise ValueError("incomplete logits verification")
    if len({r["token"] for r in runs}) != 1:
        raise ValueError("inconsistent first token")
    cache, = {r["cache"] for r in runs}
    if cache not in ("cold", "warm"):
        raise ValueError("unknown cache state")
    expected = [(i, j, m) for i in range(TRIALS) for j, m in enumerate(ORDERS[i % 6])]
    if [(int(r["trial"]), int(r["slot"]), r["mode"]) for r in runs] != expected:
        raise ValueError("incomplete startup trials")
    if [(int(r["trial"]), int(r["slot"]), r["mode"], int(r["step"])) for r in steps] != [
            (*key, i) for key in expected[:18] for i in range(256)]:
        raise ValueError("incomplete Decode trials")
    for r in runs:
        if cache == "cold" and (int(r["resident"]) or int(r["pages"]) <= 0):
            raise ValueError("cold cache required")
        if (not math.isclose(float(r["load_ms"])+float(r["prefill_ms"]), float(r["total_ms"]), rel_tol=1e-8)
                or not 0 < int(r["load_peak"]) <= int(r["peak"])):
            raise ValueError("invalid timing or memory")
        count = 0 if r["mode"] == "prefetch" else 31
        if int(r["validated"]) != count or not 0 <= int(r["waits"]) <= count:
            raise ValueError("incomplete validation")
        if r["mode"] == "async" and (r["window"], r["peak_window"]) != ("2", "2"):
            raise ValueError("fixed window changed")
        if r["mode"] == "adaptive" and not 1 <= int(r["window"]) <= int(r["peak_window"]) <= 6:
            raise ValueError("invalid adaptive window")
        for k in FIELDS:
            if (cache == "cold" and k == "private") or (cache == "warm" and k in ("major", "load_major")):
                continue
            if not math.isfinite(float(r[k])) or float(r[k]) < 0:
                raise ValueError("invalid counter")
    summary = []
    for mode in MODES:
        rows = [r for r in runs if r["mode"] == mode]
        decode = [float(r["ms"]) for r in steps if r["mode"] == mode]
        if any(not math.isfinite(x) or x <= 0 for x in decode):
            raise ValueError("invalid Decode timing")
        out = dict(cache=cache, mode=mode, runs=len(rows))
        for field in ("load_ms", "prefill_ms", "load_faults", "first_faults", "major", "waits",
                      "window", "peak_window", "wait_ns", "peak", "load_peak"):
            if not rows[0][field]:
                continue
            unit = 2**20 if field in ("peak", "load_peak") else 1e6 if field == "wait_ns" else 1
            key = field+"_MiB" if unit == 2**20 else field.replace("_ns", "_ms")
            out[key] = round(statistics.median(float(r[field]) for r in rows)/unit, 3)
        ttft = [float(r["total_ms"]) for r in rows]
        for key, values in (("ttft", ttft), ("decode", decode)):
            out[key+"_median_ms"] = round(statistics.median(values), 3)
            for q in (95, 99):
                out[f"{key}_p{q}_ms"] = round(percentile(values, q/100), 3)
        out["tok_s"] = round(1000/statistics.mean(decode), 3)
        summary.append(out)
    write(folder / "summary.csv", summary)


def main(measure, summarize, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.bench or args.reference or args.model:
        if not (args.bench and args.reference and args.model):
            parser.error("expected --bench, --model and --reference")
        args.out.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("linux"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.mpfq"
                shutil.copyfile(args.model, path)
                with path.open("rb") as file:
                    os.fsync(file.fileno())
                measure(args, path)
        else:
            measure(args, args.model)
    summarize(args.out)


if __name__ == "__main__":
    main(measure, summarize, __doc__)
