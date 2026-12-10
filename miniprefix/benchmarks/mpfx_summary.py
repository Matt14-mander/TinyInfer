"""Summarize paired CPU runs from tinyinfer_mpfx_compare, one CSV per process."""
import csv
import math
import statistics
import sys
from pathlib import Path


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(p, r, s) for p in (1, 15, 64) for r in range(4) for s in range(9)}
    keys = [(int(x["prompt"]), int(x["trial"]), int(x["step"])) for x in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"{path}: missing or duplicate samples")
    for x in rows:
        if int(x["violations"]) or x["tinyinfer_top1"] != x["miniprefix_top1"]:
            raise ValueError(f"{path}: parity failure at {x}")
        for key in ("tinyinfer_ms", "miniprefix_ms", "max_abs", "mean_abs", "cosine"):
            if not math.isfinite(float(x[key])):
                raise ValueError(f"{path}: invalid {key}")
    return dict(zip(keys, rows))


def main(paths):
    runs = [load(path) for path in paths]
    rows = [row for run in runs for row in run.values()]
    vocab, = {int(row["vocab"]) for row in rows}
    print(f"rows={len(rows)} logits={vocab * len(rows)} "
          f"max_abs={max(float(x['max_abs']) for x in rows):.8g} "
          f"mean_abs={statistics.mean(float(x['mean_abs']) for x in rows):.8g}")
    print("prompt,engine,prefill_ms,decode_ms,decode_p95_ms,decode_tok_s,prefill_tok_s")
    for prompt in (1, 15, 64):
        for engine in ("tinyinfer", "miniprefix"):
            key = engine + "_ms"
            prefill, decode = [], []
            for run in runs:
                for trial in range(4):
                    prefill.append(float(run[prompt, trial, 0][key]))
                    decode.append([float(run[prompt, trial, i][key]) for i in range(1, 9)])
            p = statistics.median(prefill)
            d = statistics.median(map(statistics.mean, decode))
            samples = sorted(t for trial in decode for t in trial)
            tail = samples[math.ceil(0.95 * len(samples)) - 1]
            print(f"{prompt},{engine},{p:.3f},{d:.3f},{tail:.3f},{1000/d:.2f},{1000*prompt/p:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: mpfx_summary.py run1.csv [run2.csv ...]")
    main([Path(arg) for arg in sys.argv[1:]])
