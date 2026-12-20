"""P10.7.2.1 balanced comparison with a frozen offline configuration."""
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


def measure(folder, bench, model):
    platform = "windows" if sys.platform == "win32" else "linux"
    offline = frozen(platform)
    folder.mkdir(parents=True, exist_ok=True)
    raw = subprocess.check_output([bench, model, SOURCE / "samples.txt", *offline, "--probe"],
                                  text=True, timeout=900)
    records = {k: [] for k in FIELDS}
    for kind, *row in csv.reader(raw.splitlines()):
        if kind not in FIELDS or len(row) != len(FIELDS[kind]):
            raise ValueError("bad benchmark record")
        records[kind].append(dict(zip(FIELDS[kind], row)))
    for kind, rows in records.items():
        write(folder / (kind+".csv"), rows)
    (folder / "offline.txt").write_text(" ".join([platform, *offline])+"\n", encoding="ascii")


def summarize(folder):
    platform, *offline = (folder / "offline.txt").read_text().split()
    if platform not in ("linux", "windows") or offline != frozen(platform):
        raise ValueError("unexpected offline teams")
    costs = read(folder / "calibration.csv")
    data = read(folder / "decode.csv")
    if [(int(r["trial"]), int(r["slot"]), r["mode"]) for r in costs] != [
            (i, j, MODES[2+(i//2+j)%2]) for i in range(12) for j in range(2)]:
        raise ValueError("unexpected calibration order")
    if [(int(r["trial"]), int(r["slot"]), r["mode"], int(r["step"])) for r in data] != [
            (i, j, MODES[(i+offset)%4], step) for i in range(12)
            for j, offset in enumerate((0, 1, 3, 2)) for step in range(64)]:
        raise ValueError("unexpected Decode order")
    for r in costs:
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
    results = []
    for mode in MODES:
        times = [int(r["ns"])/1e6 for r in data if r["mode"] == mode]
        calibration = [int(r["calibration_ns"])/1e6 for r in costs if r["mode"] == mode] or [0]
        bind = [int(r["plan_ns"])/1e3 for r in costs if r["mode"] == mode] or [0]
        out = dict(mode=mode, steps=len(times), median_ms=round(median(times), 3),
                   p95_ms=round(percentile(times, .95), 3), p99_ms=round(percentile(times, .99), 3),
                   tok_s=round(768000/sum(times), 3), calibration_ms=round(median(calibration), 4),
                   max_ms=round(max(calibration), 4), plan_us=round(median(bind), 3),
                   amortized_tok_s=round(768000/(sum(times)+sum(calibration)+sum(bind)/1000), 3))
        for i in range(12):
            out[f"text_{i+1}_tok_s"] = round(64000/sum(times[i*64:(i+1)*64]), 3)
        results.append(out)
    write(folder / "summary.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if bool(args.bench) != bool(args.model):
        parser.error("provide --bench and --model together")
    if args.bench:
        measure(args.folder, args.bench, args.model)
    summarize(args.folder)
