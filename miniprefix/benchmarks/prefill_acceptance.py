"""Run the P11.7.2 and current Prefill harnesses in alternating order."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess

from miniprefix.benchmarks.dense_recheck import pin
from miniprefix.benchmarks.prefill_report import KEY, summarize
from miniprefix.tools.verify_real_model import sha256


def shapes():
    cases = [(n, 16, 0, 0) for n in (1, 2, 4, 8, 16)]
    cases += [(4, n, 0, 0) for n in (32, 64, 128, 256)]
    cases += [(n, 64, p, 0) for n in (4, 8) for p in (50, 90)]
    cases += [(8, 64, 0, r) for r in (0, 1)]
    return {tuple(map(str, case)) + (kv,) for case in cases for kv in ("dense", "paged")}


def read_run(path, repeats):
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    # Validate both serial and batch arms, including the untimed profile.
    results = list(summarize(rows, repeats))
    if ({tuple(r[k] for k in KEY) for r in results} != shapes() or
            any(r["mode"] not in ("serial", "batch") or r["steps"] != "4" for r in rows)):
        raise ValueError("expected complete P11.7.2 matrix with four Decode steps")
    serial = {(tuple(r[k] for k in KEY), int(r["trial"])): float(r["prefill_ms"])
              for r in rows if r["mode"] == "serial"}
    batches = {}
    for r in rows:
        if r["mode"] == "batch" and int(r["trial"]) >= 0:
            key = tuple(r[k] for k in KEY), int(r["trial"])
            batches[key] = dict(r, serial_ms=serial[key])
    return batches


def compare(runs):
    groups = {}
    for old, new in runs:
        if not old or old.keys() != new.keys():
            raise ValueError("unpaired revisions")
        for (key, trial), a in old.items():
            b = new[key, trial]
            if any(a[k] != b[k] for k in ("steps", "hit", "tokens", "cow_pages", "kv_bytes")):
                raise ValueError("different KV or prompt work")
            groups.setdefault(key, []).append((a, b))
    for key, samples in sorted(groups.items()):
        row = dict(zip(KEY, key))
        row.update(trials=len(samples), hit=samples[0][0]["hit"], tokens=samples[0][0]["tokens"])
        for i, name in enumerate(("base", "final")):
            def mid(field):
                return median(float(pair[i][field]) for pair in samples)
            ms = mid("prefill_ms")
            for field, value in (("ttft_ms", ms), ("serial_ms", mid("serial_ms")),
                                 ("tpot_ms", mid("decode_ms")/4),
                                 ("new_tok_s", int(row["tokens"])*1000/ms),
                                 ("prefill_cpu_ms", mid("prefill_cpu_ms")),
                                 ("peak_mib", mid("peak_bytes")/2**20)):
                row[name+"_"+field] = round(value, 4)
        gains = [100*(1-float(b["prefill_ms"])/float(a["prefill_ms"])) for a, b in samples]
        # Compare to the local serial burst to expose host drift across processes.
        relative = [100*(1-(float(b["prefill_ms"])/b["serial_ms"]) /
                           (float(a["prefill_ms"])/a["serial_ms"])) for a, b in samples]
        row.update(paired_ttft_reduction_pct=round(median(gains), 2), wins=sum(x > 0 for x in gains),
                   serial_normalized_reduction_pct=round(median(relative), 2))
        yield row


def write_comparison(out, runs):
    rows = list(compare(runs))
    with (out/"comparison.csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "final", "model", "samples", "directory"):
        p.add_argument(name, type=Path)
    p.add_argument("--mask", type=lambda v: int(v, 0), default=0x55)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if (min(args.mask, args.rounds, args.repeats) < 1 or
            args.base.resolve() == args.final.resolve()):
        p.error("positive mask, rounds and repeats and distinct binaries required")
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    meta = {name: sha256(getattr(args, name)) for name in ("base", "final", "model", "samples")}
    meta.update(mask=args.mask, rounds=args.rounds, repeats=args.repeats)
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    runs = []
    for rep in range(args.rounds):
        pair = {}
        for name in (("final", "base") if rep % 2 else ("base", "final")):
            path = out/f"{name}-{rep}.csv"
            cmd = [getattr(args, name), args.model, args.samples, str(args.repeats)]
            with path.open("wb") as dst, subprocess.Popen(cmd, stdout=dst) as proc:
                pin(proc, args.mask)
                if proc.wait():
                    raise RuntimeError(f"{name} failed in round {rep}")
            pair[name] = read_run(path, args.repeats)
            print(path, flush=True)
        runs.append((pair["base"], pair["final"]))
    write_comparison(out, runs)


if __name__ == "__main__":
    main()
