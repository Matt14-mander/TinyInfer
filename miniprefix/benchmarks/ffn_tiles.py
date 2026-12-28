"""Validate rotating FFN tile comparisons using the P11.7.4.1 traffic model."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from miniprefix.benchmarks.prefill_gemm_report import PAGED, SHAPES, THREADS, validate, work

TILES = ("baseline", "r4", "r5", "r6")
FFN = ("gate_up", "down")


def sweep(paged):
    if paged:
        for batch, tokens in PAGED:
            if tokens >= 16:
                for threads in (4,8):
                    yield batch, tokens, threads
    else:
        for power in range(3,11):
            for threads in THREADS:
                yield 0, 2**power, threads


def summarize(rows, repeats, paged, verify=False):
    if verify and not paged:
        raise ValueError("verify requires model data")
    tiles = ("baseline", "auto") if verify else TILES + ("auto",) if paged else TILES
    stages = tuple(SHAPES) if paged else FFN
    shapes = list(sweep(paged))
    samples = defaultdict(dict)
    if repeats < 1:
        raise ValueError("positive repeats required")
    for row in rows:
        tile = row["mode"]
        key, trial, ns, total = validate(dict(row, mode="paged" if paged else "reuse"))
        _, stage, m, batch, tokens, threads = key
        shape = batch, tokens if paged else m, threads
        if shape not in shapes or tile not in tiles or stage not in stages or trial >= repeats:
            raise ValueError("invalid tile measurement")
        burst = samples[shape,tile,trial]
        if stage in burst or burst.setdefault("total",total) != total:
            raise ValueError("duplicate projection or inconsistent Prefill")
        burst[stage] = ns

    for shape in shapes:
        b, tokens, threads = shape
        for tile in tiles:
            trials = [samples[shape,tile,t] for t in range(repeats)]
            for r in trials:
                if len(r) != len(stages)+1 or (paged and sum(r[s] for s in stages)>r["total"]):
                    raise ValueError("missing or overlapping measurements")
                r["ffn"] = sum(r[s] for s in FFN)
            for stage in (*FFN,"ffn",*(("total",) if paged else ())):
                base = [samples[shape,"baseline",t][stage] for t in range(repeats)]
                values = [r[stage] for r in trials]
                ns = median(values)
                layers = 30 if paged else 1
                ops = traffic = 0
                for s in (FFN if stage=="ffn" else (stage,) if stage!="total" else ()):
                    count, w, x, y = work(tokens,*SHAPES[s])
                    ops += count*layers
                    traffic += (w+x+y)*layers
                yield dict(batch=b,rows=tokens,threads=threads,tile=tile,stage=stage,
                           trials=repeats,ms=ns/1e6,speedup=median(base)/ns,
                           paired_speedup=median(a/v for a,v in zip(base,values)),
                           wins=sum(a>v for a,v in zip(base,values)),
                           GOP_s=ops/ns if ops else "",effective_GB_s=traffic/ns if traffic else "",
                           prefill_tok_s=tokens*1e9/ns if stage=="total" else "")


def report(path, repeats, paged, verify=False):
    with path.open(newline="") as f:
        rows = list(summarize(csv.DictReader(f),repeats,paged,verify))
    with path.with_suffix(".summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("repeats", type=int)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report(args.csv,args.repeats,args.paged,args.verify)
