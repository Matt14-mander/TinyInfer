"""MPFQ0004 cost window and Linux steady-state controls."""
import csv
import itertools
import math
import statistics
import subprocess
import sys

from int4_warmup import SOURCE, FIELDS, main, percentile, startup, verify, write

MODES = ("prefetch", "async", "adaptive", "cost")
STEADY = ("prefetch", "async", "cost")
# Balanced slot and immediate predecessor counts.
ORDERS = [[MODES[(i+j) % 4] for j in (0, 1, 3, 2)] for i in range(4)]
TRIALS = 104
EXTRA = ("compute_ns", "check_ns", "samples", "window_sum")
USAGE = ("trial", "slot", "mode", "mapping", "cpu_us", "minor", "major", "voluntary", "involuntary")
DISPATCH = ("trial", "mode", "ms", "submissions", "last_worker_ns", "worker_tasks")


def dispatch(bench, model, folder):
    raw = subprocess.check_output([bench, "dispatch-cost", model, SOURCE / "samples.txt"],
                                  text=True, timeout=600)
    rows = list(csv.reader(raw.splitlines()))
    if any(len(row) != len(DISPATCH) for row in rows):
        raise ValueError("unexpected dispatch row")
    write(folder / "dispatch.csv", [dict(zip(DISPATCH, row)) for row in rows])


def measure(args, model):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Linux required for guest affinity and usage counters")
    startup(args, model, ORDERS, TRIALS, EXTRA)
    steps, counters = [], []
    for rotation in range(3):
        for pin in (("pin", "free") if rotation == 1 else ("free", "pin")):
            command = [args.bench, "probe-cost", model, SOURCE / "samples.txt", str(rotation), pin]
            proc = subprocess.run(command, capture_output=True, timeout=600, text=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            for trial, slot, mode, step, ms in csv.reader(proc.stdout.splitlines()):
                steps.append(dict(rotation=rotation, affinity=pin, trial=trial,
                                  slot=slot, mode=mode, step=step, ms=ms))
            for row in csv.reader(proc.stderr.splitlines()):
                if len(row) != len(USAGE):
                    raise ValueError("unexpected usage row")
                counters.append(dict(rotation=rotation, affinity=pin, **dict(zip(USAGE, row))))
            write(args.out / "decode.csv", steps)
            write(args.out / "usage.csv", counters)
            print(rotation, pin, flush=True)
    verify(args, model, MODES)
    dispatch(args.bench, model, args.out)


def timings(out, name, values):
    if not all(math.isfinite(t) and t > 0 for t in values):
        raise ValueError("invalid latency")
    out[name+"_median_ms"] = round(statistics.median(values), 3)
    for q in (95, 99):
        out[f"{name}_p{q}_ms"] = round(percentile(values, q/100), 3)


def summarize(folder):
    def read(name):
        with (folder / name).open(encoding="ascii") as f:
            return list(csv.DictReader(f))

    runs, checks = read("startup.csv"), read("logits.csv")
    texts = [s.split()[1] for s in (SOURCE/"samples.txt").read_text().splitlines() if s.startswith("text ")]
    if ([(r["mode"], r["text"]) for r in checks] != list(itertools.product(MODES, texts)) or
            any((r["identical_positions"], r["vocab"]) != ("65", "49152") for r in checks)):
        raise ValueError("incomplete logits verification")
    expected = [(i, j, mode) for i in range(TRIALS) for j, mode in enumerate(ORDERS[i % 4])]
    if [(int(r["trial"]), int(r["slot"]), r["mode"]) for r in runs] != expected:
        raise ValueError("startup order")
    for r in runs:
        if (r["cache"] != "cold" or int(r["resident"]) or int(r["pages"]) <= 0 or
                r["token"] != "284" or not 0 < int(r["load_peak"]) <= int(r["peak"]) or
                min(float(r["load_ms"]), float(r["prefill_ms"])) <= 0 or
                not math.isclose(float(r["total_ms"]), float(r["load_ms"])+float(r["prefill_ms"]),
                                 rel_tol=1e-8)):
            raise ValueError("invalid startup")
        for k in FIELDS + EXTRA:
            if k != "private" and (not math.isfinite(float(r[k])) or float(r[k]) < 0):
                raise ValueError("invalid counter")
        n = 0 if r["mode"] == "prefetch" else 31
        if int(r["validated"]) != n or int(r["waits"]) > n:
            raise ValueError("missing groups")
        bounds = {"prefetch": (0, 0), "async": (2, 2), "adaptive": (1, 6), "cost": (2, 6)}
        lo, hi = bounds[r["mode"]]
        peak = int(r["peak_window"])
        if not lo <= int(r["window"]) <= peak <= hi or (n and peak < 2):
            raise ValueError("invalid window")
        if r["mode"] == "cost":
            if (int(r["samples"]) != 30 or not 60 <= int(r["window_sum"]) <= 30*peak or
                    min(int(r["compute_ns"]), int(r["check_ns"])) <= 0):
                raise ValueError("invalid cost observation")
        elif any(int(r[k]) for k in EXTRA):
            raise ValueError("legacy mode sampled")
    summary = []
    for mode in MODES:
        data = [r for r in runs if r["mode"] == mode]
        out = dict(mode=mode, runs=len(data))
        timings(out, "ttft", [float(r["total_ms"]) for r in data])
        for key, divisor in (("load_ms", 1), ("peak", 2**20), ("major", 1), ("waits", 1),
                             ("wait_ns", 1e6), ("compute_ns", 1e6), ("check_ns", 1e6),
                             ("window_sum", 30), ("peak_window", 1)):
            label = {"peak": "peak_MiB", "window_sum": "mean_target"}.get(key, key.replace("_ns", "_ms"))
            out[label] = round(statistics.median(float(r[key]) for r in data)/divisor, 3)
        summary.append(out)
    steps, counters = read("decode.csv"), read("usage.csv")
    blocks = []
    for rotation in range(3):
        for affinity in (("pin", "free") if rotation == 1 else ("free", "pin")):
            for trial in range(2):
                for slot in range(3):
                    mapping = (rotation + (2-slot if trial else slot)) % 3
                    mode = STEADY[(mapping + rotation) % 3]
                    blocks.append((rotation, affinity, trial, slot, mode, mapping))

    def key(r):
        return int(r["rotation"]), r["affinity"], int(r["trial"]), int(r["slot"]), r["mode"]

    if [(*key(r), int(r["mapping"])) for r in counters] != blocks or [
            (*key(r), int(r["step"])) for r in steps] != [
            (*b[:-1], i) for b in blocks for i in range(256)]:
        raise ValueError("invalid mapping or decode order")
    for i, r in enumerate(counters):
        if int(r["cpu_us"]) <= 0 or any(int(r[k]) < 0 for k in USAGE[5:]):
            raise ValueError("invalid usage")
        values = [float(s["ms"]) for s in steps[i*256:(i+1)*256]]
        if any(not math.isfinite(t) or t <= 0 for t in values):
            raise ValueError("invalid step")
        elapsed = sum(values)
        r["wall_ms"] = round(elapsed, 3)
        r["tok_s"] = round(256000/elapsed, 3)
    results = []
    for affinity, mode in itertools.product(("free", "pin"), STEADY):
        data = [r for r in counters if r["affinity"] == affinity and r["mode"] == mode]
        values = [float(r["ms"]) for r in steps if r["affinity"] == affinity and r["mode"] == mode]
        out = dict(affinity=affinity, mode=mode)
        timings(out, "decode", values)
        out["tok_s"] = round(1000/statistics.mean(values), 3)
        for field in USAGE[4:]:
            out[field] = sum(int(r[field]) for r in data)
        results.append(out)
    controls = read("dispatch.csv")
    variants = ("single", "pool", "profile")
    if [(int(r["trial"]), r["mode"]) for r in controls] != [
            (i, m) for i, order in enumerate(itertools.permutations(variants)) for m in order]:
        raise ValueError("missing dispatch control")
    for r in controls:
        if not math.isfinite(float(r["ms"])) or float(r["ms"]) <= 0:
            raise ValueError("invalid dispatch time")
        counts = [int(r[k]) for k in DISPATCH[3:]]
        if (min(counts) <= 0 if r["mode"] == "profile" else any(counts)):
            raise ValueError("invalid dispatch profile")
    write(folder / "summary.csv", summary)
    write(folder / "steady.csv", results)
    write(folder / "blocks.csv", counters)


if __name__ == "__main__":
    main(measure, summarize, __doc__)
