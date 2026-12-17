"""Validate and summarize paired SmolLM2 W4A8 measurements (Python standard library)."""
import csv
import itertools
import math
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
MODES = ("w8a8", "w4a8")
TEXTS = ("english", "chinese", "python")


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii", newline="") as file:
        return list(csv.DictReader(file))


def indexed(name, fields, dimensions):
    rows = read(name)
    result = {tuple(r[k] for k in fields): r for r in rows}
    expected = set(itertools.product(*(map(str, d) for d in dimensions)))
    if result.keys() != expected or len(rows) != len(expected):
        raise ValueError(f"incomplete or duplicate {name} samples")
    return result


def positive(value):
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"invalid measurement {value}")
    return x


memory = read("memory")
packed = {}
for mode in MODES:
    rows = [r for r in memory if r["mode"] == mode]
    if len(rows) != 3 or len({r["packed_bytes"] for r in rows}) != 1:
        raise ValueError("invalid memory samples")
    packed[mode] = int(rows[0]["packed_bytes"])
    for field in ("packed_bytes", "model_bytes", "workspace_bytes", "working_set",
                  "private_bytes", "peak_working_set"):
        if rows[0][field]:
            print(mode, field, round(median(positive(r[field]) for r in rows) / 2**20, 4), "MiB")

cases = ("hot", "read", "stream")
micro = indexed("micro", ("case", "trial", "mode"), (cases, range(11), MODES))
for case in cases:
    for mode in MODES:
        series = [micro[case, str(i), mode] for i in range(11)]
        if len({r["digest"] for r in series}) != 1:
            raise ValueError("unstable microbenchmark output")
        ms = median(positive(r["ms"]) for r in series)
        print(case, mode, round(ms * 1e6, 2), "ns", round(int(series[0]["bytes"]) / ms / 1e6, 3),
              "GB/s payload")
    ratios = [float(micro[case, str(i), "w4a8"]["ms"]) / float(micro[case, str(i), "w8a8"]["ms"])
              for i in range(11)]
    print(case, "paired W4/W8 time", round(median(ratios), 4))

decode = indexed("decode", ("text", "trial", "mode"), (TEXTS, range(4), MODES))
pairs = []
for text, trial in itertools.product(TEXTS, map(str, range(4))):
    rows = [decode[text, trial, mode] for mode in MODES]
    if {r["slot"] for r in rows} != {"0", "1"} or any(r["threads"] != "16" for r in rows):
        raise ValueError("invalid timing pair")
    pairs.append([positive(r["decode_ms"]) for r in rows])
for mode, series in zip(MODES, zip(*pairs)):
    ms = median(series)
    print(mode, round(ms, 4), "ms/step", round(1000/ms, 3), "tok/s",
          round(packed[mode]/ms/1e6, 3), "GB/s payload")
print("paired speedup", round(median(a/b for a, b in pairs), 4), "W4 wins", sum(b < a for a, b in pairs))

errors = indexed("logits", ("text", "step"), (TEXTS, range(65)))
if any(int(r["vocab"]) != 49152 or not all(math.isfinite(float(r[k])) for k in
       ("mae", "rmse", "max_abs", "cosine")) for r in errors.values()):
    raise ValueError("invalid logit data")
print("sample count MAE RMSE max_abs mean_cosine same_top1")
for name in (*TEXTS, "all", "decode_only"):
    rows = [r for (t, s), r in errors.items()
            if name == t or name == "all" or (name == "decode_only" and s != "0")]
    print(name, len(rows), round(mean(float(r["mae"]) for r in rows), 6),
          round(math.sqrt(mean(float(r["rmse"])**2 for r in rows)), 6),
          max(float(r["max_abs"]) for r in rows), round(mean(float(r["cosine"]) for r in rows), 6),
          sum(r["w8_top1"] == r["w4_top1"] for r in rows))
