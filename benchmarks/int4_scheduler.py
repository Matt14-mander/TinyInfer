"""Compare original, P10.7.1 offline and calibrated projection teams."""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from int4_deploy import ROOT, SOURCE, write
from int4_scaling import CAPS, GROUPS, percentile, read

MODES = ("baseline", "auto", "offline")
RUNS = 2
COSTS = ("calibration_ns", "plan_ns", "ns_per_byte", "dispatch2_ns", "dispatch4_ns",
         "dispatch8_ns", "dispatch16_ns")
GAPS = tuple(f"{gap}{t}_ns" for t in (2, 4, 8, 16) for gap in ("short", "long"))
FIELDS = ("trial", *COSTS, *GAPS, *GROUPS)


def frozen(platform):
    return (ROOT / "int4-scaling" / platform / "selected.txt").read_text().split()


def measure(folder, bench, model):
    platform = "windows" if sys.platform == "win32" else "linux"
    offline = frozen(platform)
    folder.mkdir(parents=True, exist_ok=True)
    calibration, decode = [], []
    # The scaling executable skips the first calibration text. Reserve
    # texts 8..13 for final validation after the exploratory 2..7 runs.
    texts = [s for s in (SOURCE / "samples.txt").read_text().splitlines() if s.startswith("text ")]
    for run in range(RUNS):
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples.txt"
            samples.write_text("\n".join(texts[6:13])+"\n", encoding="ascii")
            raw = subprocess.check_output([bench, model, samples, *offline, "--auto"],
                                          text=True, timeout=900)
        rows = csv.reader(raw.splitlines())
        header = next(rows)
        for row in rows:
            if row[0] == "calibration":
                if len(row) != len(FIELDS)+1:
                    raise ValueError("invalid calibration record")
                calibration.append(dict(platform=platform, run=run, offline=" ".join(offline),
                                        **dict(zip(FIELDS, row[1:]))))
            else:
                if len(row) != len(header):
                    raise ValueError("invalid Decode record")
                item = dict(zip(header, row))
                if item["mode"] == "selected":
                    item["mode"] = "offline"
                decode.append(dict(run=run, **item))
        write(folder / "calibration.csv", calibration)
        write(folder / "decode.csv", decode)
        print(platform, run, "verified", flush=True)


def summarize(folder):
    costs = read(folder / "calibration.csv")
    steps = read(folder / "decode.csv")
    if [(int(r["run"]), int(r["trial"])) for r in costs] != list(itertools.product(range(RUNS), range(6))):
        raise ValueError("incomplete calibration")
    platform, = {r["platform"] for r in costs}
    if platform not in ("linux", "windows"):
        raise ValueError("unknown platform")
    offline = frozen(platform)
    for r in costs:
        if r["offline"].split() != offline:
            raise ValueError("offline teams changed")
        if any(not math.isfinite(float(r[k])) or float(r[k]) <= 0 for k in COSTS + GAPS):
            raise ValueError("invalid calibration")
        for team in (2, 4, 8, 16):
            expected_ns = (float(r[f"short{team}_ns"]) + float(r[f"long{team}_ns"]))/2
            if not math.isclose(float(r[f"dispatch{team}_ns"]), expected_ns, rel_tol=1e-5):
                raise ValueError("dispatch cost differs from calibration")
        for group, cap in zip(GROUPS, CAPS):
            team = int(r[group])
            if team not in (1, 2, 4, 8, 16) or team > cap:
                raise ValueError("invalid calibrated team")
    expected = [(run, t, s, m, i) for run in range(RUNS)
                for t, order in enumerate(itertools.permutations(MODES))
                for s, m in enumerate(order) for i in range(64)]
    if [(int(r["run"]), int(r["trial"]), int(r["slot"]), r["mode"], int(r["step"]))
            for r in steps] != expected:
        raise ValueError("incomplete Decode order")
    if any(int(r["ns"]) <= 0 or int(r["identical_logits"]) != 49152 for r in steps):
        raise ValueError("invalid latency or incomplete logits")
    results = []
    for run in (*range(RUNS), "all"):
        samples = [c for c in costs if run == "all" or int(c["run"]) == run]
        for mode in MODES:
            times = [int(r["ns"])/1e6 for r in steps if r["mode"] == mode and
                     (run == "all" or int(r["run"]) == run)]
            startup = [int(c["calibration_ns"])/1e6 if mode == "auto" else 0 for c in samples]
            planning = [int(c["plan_ns"])/1e3 if mode == "auto" else 0 for c in samples]
            total = sum(times) + sum(startup) + sum(planning)/1000
            results.append(dict(run=run, mode=mode, steps=len(times),
                                median_ms=round(median(times), 3),
                                p95_ms=round(percentile(times, .95), 3),
                                p99_ms=round(percentile(times, .99), 3),
                                tok_s=round(len(times)*1000/sum(times), 3),
                                calibration_ms=round(median(startup), 4),
                                calibration_max_ms=round(max(startup), 4),
                                plan_us=round(median(planning), 3),
                                amortized_tok_s=round(len(times)*1000/total, 3)))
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
