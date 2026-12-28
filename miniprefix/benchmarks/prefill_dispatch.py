"""Paired SmolLM2-135M dispatch measurements. Negative trials trace pool entry."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

SHAPES = ((4, 4), (8, 8), (8, 16), (4, 64), (8, 32), (16, 16), (8, 64), (8, 128))
STAGES = ("prefill", "qkv", "o", "gate_up", "down", "head")


def modes(rows):
    return ("separate", "joint", "balanced") + (
        ("mixed", "balanced_mixed") if rows == 256 else ())


def summarize(paths, repeats):
    if repeats < 1 or not paths:
        raise ValueError("missing trials")
    groups = defaultdict(list)
    expected = {(b, n, t, i, m) for b, n in SHAPES for t in (4, 8)
                for i in range(-2, repeats) for m in modes(b*n)}
    for path in paths:
        records = {}
        with path.open(newline="") as src:
            for row in csv.DictReader(src):
                m = row.pop("mode")
                r = {k: int(v) for k, v in row.items()}
                key = r["batch"], r["length"], r["threads"], r["trial"], m
                if key in records or key not in expected or r["identical"] != 1:
                    raise ValueError(f"unexpected, duplicate or unequal logits at {key}")
                if min(r[s+"_ns"] for s in STAGES) <= 0:
                    raise ValueError(f"invalid timing at {key}")
                records[key] = r
        if records.keys() != expected:
            raise ValueError(f"incomplete sweep in {path}")
        for (b, n, t, i, m), r in sorted(records.items()):
            ref = records[b, n, t, i, "separate"]
            if i < 0:
                saved = 0 if m in ("separate", "mixed") else 30
                if (r["submissions"] <= 0 or r["last_worker_ns"] <= 0 or
                        ref["submissions"] - r["submissions"] != saved):
                    raise ValueError("unexpected pool diagnostics")
            elif r["submissions"] or r["last_worker_ns"]:
                raise ValueError("traced timing trial")
            control = {"balanced": "joint", "balanced_mixed": "balanced"}.get(m, "separate")
            groups[b, n, t, m, control].append((r, ref, records[b, n, t, i, control]))

    for (b, n, t, m, control), pairs in groups.items():
        diag = [r for r, _, _ in pairs if r["trial"] < 0]
        timed = [(r, ref) for r, ref, _ in pairs if r["trial"] >= 0]
        ms = {s+"_ms": median(r[s+"_ns"] for r, _ in timed)/1e6 for s in STAGES}
        gains = [100*(1-r["prefill_ns"]/ref["prefill_ns"]) for r, ref in timed]
        relative = [100*(1-r["prefill_ns"]/base["prefill_ns"])
                    for r, _, base in pairs if r["trial"] >= 0]
        yield dict(batch=b, length=n, threads=t, mode=m, trials=len(gains),
                   submissions=median(r["submissions"] for r in diag),
                   entry_ms=round(median(r["last_worker_ns"] for r in diag)/1e6, 4),
                   **{k: round(v, 4) for k, v in ms.items()},
                   tokens_s=round(b*n*1000/ms["prefill_ms"], 1),
                   paired_reduction_pct=round(median(gains), 2),
                   wins=sum(g > 0 for g in gains), control=control,
                   vs_control_pct=round(median(relative), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.paths, args.repeats))
    with args.output.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
