"""P10.7.2.1 / P10.7.3 balanced comparison with a frozen offline configuration."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

from int4_scheduler import CAPS, GROUPS, SOURCE, frozen, percentile, read, write

MODES = ("baseline", "offline", "gap", "measured")
PROBES = tuple(f"{field}{n}_ns" for n in (2, 4, 8, 16) for field in ("dispatch", "median", "upper"))
FIELDS = {
    "calibration": ("trial", "slot", "mode", "calibration_ns", "plan_ns", "serial_ns", *PROBES, *GROUPS),
    "decode": ("trial", "slot", "mode", "step", "ns", "identical_logits"),
}


SHAPES = ("square", "qkv", "down", "gate_up")
STABLE_FIELDS = ("trial", "slot", "mode", "calibration_ns", "plan_ns", "expired",
                 *(f"{shape}_{field}_ns" for shape in SHAPES for field in
                   ("serial", "median2", "upper2", "median4", "upper4", "median8", "upper8")), *GROUPS)


def measure(folder, bench, model, stable=False):
    fields = dict(FIELDS, calibration=STABLE_FIELDS) if stable else FIELDS
    platform = "windows" if sys.platform == "win32" else "linux"
    offline = frozen(platform)
    folder.mkdir(parents=True, exist_ok=True)
    raw = subprocess.check_output([bench, model, SOURCE / "samples.txt", *offline, "--stable" if stable else "--probe"],
                                  text=True, timeout=900)
    records = {k: [] for k in fields}
    for kind, *row in csv.reader(raw.splitlines()):
        if kind not in fields or len(row) != len(fields[kind]):
            raise ValueError("bad benchmark record")
        records[kind].append(dict(zip(fields[kind], row)))
    for kind, rows in records.items():
        write(folder / (kind+".csv"), rows)
    (folder / "offline.txt").write_text(" ".join([platform, *offline])+"\n", encoding="ascii")


def validate_stable(r):
    if r["expired"] not in ("0", "1") or int(r["calibration_ns"]) <= 0 or int(r["plan_ns"]) <= 0:
        raise ValueError("invalid calibration")
    for shape in SHAPES:
        serial = float(r[f"{shape}_serial_ns"])
        expected = r["mode"] == "stable"
        if not math.isfinite(serial) or serial < 0 or (not expected and serial) or (
                expected and r["expired"] == "0" and not serial):
            raise ValueError("invalid serial probe")
        missing = not serial
        for n in (2, 4, 8):
            mid = float(r[f"{shape}_median{n}_ns"])
            high = float(r[f"{shape}_upper{n}_ns"])
            if not (0 <= mid <= high < math.inf) or (missing and high) or (
                    not mid and (high or (not missing and r["expired"] == "0"))):
                raise ValueError("invalid parallel probe")
            missing = not mid or mid >= serial


def summarize(folder):
    platform, *offline = (folder / "offline.txt").read_text().split()
    if platform not in ("linux", "windows") or offline != frozen(platform):
        raise ValueError("unexpected offline teams")
    costs = read(folder / "calibration.csv")
    data = read(folder / "decode.csv")
    stable = bool(costs and "expired" in costs[0])
    modes = ("baseline", "offline", "measured", "stable") if stable else MODES
    if [(int(r["trial"]), int(r["slot"]), r["mode"]) for r in costs] != [
            (i, j, modes[2+(i//2+j)%2]) for i in range(12) for j in range(2)]:
        raise ValueError("unexpected calibration order")
    if [(int(r["trial"]), int(r["slot"]), r["mode"], int(r["step"])) for r in data] != [
            (i, j, modes[(i+offset)%4], step) for i in range(12)
            for j, offset in enumerate((0, 1, 3, 2)) for step in range(64)]:
        raise ValueError("unexpected Decode order")
    for r in costs:
        if stable:
            validate_stable(r)
        else:
            for k in ("calibration_ns", "plan_ns", "serial_ns", *PROBES):
                value = float(r[k])
                absent = ((r["mode"] == "gap" and k.startswith(("serial", "median", "upper")))
                          or k in ("median16_ns", "upper16_ns"))
                if not math.isfinite(value) or value < 0 or (value == 0) != absent:
                    raise ValueError("missing or invalid latency")
            for t in (2, 4, 8):
                if float(r[f"upper{t}_ns"]) < float(r[f"median{t}_ns"]):
                    raise ValueError("invalid probe quantile")
        if any(int(r[k]) not in (1, 2, 4, 8, 16) or int(r[k]) > cap
               for k, cap in zip(GROUPS, CAPS)):
            raise ValueError("invalid team")
    if any(int(r["ns"]) <= 0 or int(r["identical_logits"]) != 49152 for r in data):
        raise ValueError("bad timing or incomplete logits")
    write(folder / "summary.csv", aggregate(modes, costs, data))
    return platform, modes, costs, data


def aggregate(modes, costs, data):
    results = []
    for mode in modes:
        times = [int(r["ns"])/1e6 for r in data if r["mode"] == mode]
        calibration = [int(r["calibration_ns"])/1e6 for r in costs if r["mode"] == mode] or [0]
        bind = [int(r["plan_ns"])/1e3 for r in costs if r["mode"] == mode] or [0]
        out = dict(mode=mode, steps=len(times), median_ms=round(median(times), 3),
                   p95_ms=round(percentile(times, .95), 3), p99_ms=round(percentile(times, .99), 3),
                   tok_s=round(len(times)*1000/sum(times), 3), calibration_ms=round(median(calibration), 4),
                   max_ms=round(max(calibration), 4), plan_us=round(median(bind), 3),
                   amortized_tok_s=round(len(times)*1000/(sum(times)+sum(calibration)+sum(bind)/1000), 3))
        for i in range(len(times)//64):
            out[f"text_{i+1}_tok_s"] = round(64000/sum(times[i*64:(i+1)*64]), 3)
        results.append(out)
    return results


def pool_runs(folders):
    runs = [summarize(folder) for folder in folders]
    platform, modes = runs[0][:2]
    if any(run[:2] != (platform, modes) for run in runs):
        raise ValueError("mixed platforms or policies")
    return aggregate(modes, [r for run in runs for r in run[2]], [r for run in runs for r in run[3]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--stable", action="store_true", help="compare P10.7.2.1 and P10.7.3")
    parser.add_argument("--pool", type=Path, nargs="+", help="additional runs to pool with folder")
    args = parser.parse_args()
    if bool(args.bench) != bool(args.model):
        parser.error("provide --bench and --model together")
    if args.bench:
        measure(args.folder, args.bench, args.model, args.stable)
    if args.pool:
        for row in pool_runs([args.folder, *args.pool]):
            print(*(v for k, v in row.items() if not k.startswith("text_")))
    else:
        summarize(args.folder)
