"""Aggregate one or more complete tinyinfer_mpfx_profile CSV files."""
import csv
import sys
from pathlib import Path
from statistics import median


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    keys = {(r["prompt"], r["trial"], r["step"]) for r in rows}
    expected = {(p, t, s) for p in (1, 15, 64) for t in range(4) for s in range(9)}
    if keys != expected or len(rows) != len(expected):
        raise ValueError(f"{path}: missing or duplicate samples")
    for r in rows:
        if min(r.values()) < 0 or not r["off_ns"] or not r["on_ns"]:
            raise ValueError(f"{path}: invalid timing")
        if r["softmax_ns"] > r["attention_ns"]:
            raise ValueError(f"{path}: softmax exceeds attention")
        stages = sum(v for k, v in r.items()
                     if k.endswith("_ns") and k not in ("on_ns", "off_ns", "softmax_ns"))
        r["other_ns"] = r["on_ns"] - stages
        if r["other_ns"] < 0:
            raise ValueError(f"{path}: stage overlap")
    return rows


def main(paths):
    runs = [read(p) for p in paths]
    fields = [k for k in runs[0][0] if k.endswith("_ns")]
    print("prompt,phase,off_ms,on_ms,paired_delta_pct," +
          ",".join(k[:-3] + "_pct" for k in fields[2:]))
    for prompt in (1, 15, 64):
        for decode in (False, True):
            trials = []
            for rows in runs:
                for trial in range(4):
                    group = [r for r in rows if r["prompt"] == prompt and
                             r["trial"] == trial and bool(r["step"]) == decode]
                    trials.append({k: sum(r[k] for r in group) / len(group) for k in fields})
            times = [median(t[k] for t in trials) / 1e6 for k in fields[:2]]
            delta = median(100 * (t["on_ns"] / t["off_ns"] - 1) for t in trials)
            shares = [median(100 * t[k] / t["on_ns"] for t in trials) for k in fields[2:]]
            phase = "decode" if decode else "prefill"
            print(f"{prompt},{phase}," + ",".join(f"{v:.3f}" for v in times + [delta] + shares))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: mpfx_profile_summary.py run1.csv [run2.csv ...]")
    main([Path(p) for p in sys.argv[1:]])
