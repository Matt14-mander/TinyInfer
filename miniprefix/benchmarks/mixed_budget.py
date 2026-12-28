"""Paired open-loop scheduling with distinct mixed-length SmolLM2 prompts."""
import argparse
from contextlib import contextmanager, ExitStack
import csv
import gzip
import json
import os
from pathlib import Path
import random
from statistics import mean, median

from miniprefix.benchmarks.baseline import measure, percentile
from miniprefix.benchmarks.cpu_sustained import counters, verify
from miniprefix.benchmarks.dense_recheck import NativeEngine, ROOT, pin
from miniprefix.benchmarks.sustained import arrivals, metrics
from miniprefix.tools.verify_real_model import sha256

CONFIG = dict(context=160, batch_size=8, token_budget=256, chunk_size=96,
              block_tokens=16, kv_blocks=256)
LENGTHS = (24, 64, 128)
PREFIX = 17
OUTPUT = 12
TARGET = "MINIPREFIX_DECODE_TARGET_US"


def prompts(count):
    # A unique token after the shared partial page prevents accidental longer hits.
    corpus = [int(x) for line in (ROOT/"docs/benchmarks/int4-objective/samples.txt").read_text().splitlines()
              if line.startswith("text ") for x in line.split()[2:]]
    seen = set()
    result = []
    for i in range(PREFIX, len(corpus)-max(LENGTHS)):
        if corpus[i] in seen:
            continue
        seen.add(corpus[i])
        n = LENGTHS[len(result) % len(LENGTHS)]
        result.append(corpus[:PREFIX] + corpus[i:i+n-PREFIX])
        if len(result) == count:
            return result
    raise ValueError("not enough distinct suffixes")


@contextmanager
def worker(exe, args, target, backend, **config):
    previous = os.environ.get(TARGET)
    os.environ[TARGET] = str(target)
    try:
        engine = NativeEngine(exe, args.model, backend, **config)
    finally:
        if previous is None:
            os.environ.pop(TARGET, None)
        else:
            os.environ[TARGET] = previous
    with engine:
        pin(engine.process, args.mask)
        yield engine


def oracle(args):
    with worker(args.base, args, 0, "cpu-w8a8", context=160, batch_size=1, chunk_size=128,
                token_budget=128) as e:
        for i, ids in enumerate(prompts(args.requests)):
            e.submit(str(i), ids, OUTPUT, None)
            events = []
            while e.pending:
                events.extend(e.step())
            if len(events) != OUTPUT or events[-1]["finish_reason"] != "length":
                raise RuntimeError("invalid dense reference")
            yield dict(prompt_tokens=ids, max_new_tokens=OUTPUT,
                       expected_tokens=[v["token_id"] for v in events])


def run(args):
    refs = list(oracle(args))
    header = dict(config=CONFIG, target_us=args.target_us, mask=args.mask, seed=args.seed,
                  repeats=args.repeats, rates=args.rates, requests=args.requests, prompts=refs,
                  policy=os.getenv("MINIPREFIX_CPU_POLICY", "blocking"),
                  hashes={key: sha256(getattr(args, key)) for key in ("model", "base", "final")})
    with gzip.open(args.output, "wt", encoding="utf8") as out:
        print(json.dumps(header), file=out)
        for cache in ("off", "shared"):
            with ExitStack() as stack:
                engines = {}
                for name, exe, target in (("base", args.base, 0), ("final", args.final, args.target_us)):
                    e = stack.enter_context(worker(exe, args, target, "cpu-w8a8-paged",
                                            prefix_cache_blocks=128 if cache == "shared" else 0, **CONFIG))
                    engines[name] = e
                    measure(e, arrivals(refs, 6, 128, args.seed))
                    e.clear_prefix_cache()
                for rep in range(args.repeats):
                    rates = args.rates.copy()
                    rng = random.Random(args.seed+rep)
                    rng.shuffle(rates)
                    sequence = refs.copy()
                    rng.shuffle(sequence)
                    for rate in rates:
                        workload = arrivals(sequence, args.requests, rate, args.seed+rep)
                        key = f"{rep}-{rate}-"
                        for req in workload:
                            req["request_id"] = key+req["request_id"]
                        for name in (("final", "base") if rep % 2 else ("base", "final")):
                            e = engines[name]
                            if cache == "shared":
                                e.submit(key+"seed", refs[0]["prompt_tokens"][:PREFIX], 1, None)
                                while e.pending:
                                    e.step()
                            before = counters(e, True)
                            sample = measure(e, workload)
                            diff = {k: v-before[k] for k, v in counters(e, True).items()}
                            verify("off" if cache == "off" else "cold", workload, diff)
                            if diff["prefix_reused_tokens"] != (PREFIX*len(refs) if cache == "shared" else 0):
                                raise RuntimeError("unexpected prefix reuse")
                            e.clear_prefix_cache()
                            if e.stats()["kv_live_blocks"] or e.stats()["live_sequences"]:
                                raise RuntimeError("incomplete drain")
                            for q, request in zip(sample["requests"], workload):
                                q["length"] = len(request["prompt_tokens"])
                            record = dict(cache=cache, rate=rate, repeat=rep, version=name, counters=diff,
                                          metrics=metrics(sample, CONFIG["batch_size"]), rows=sample["requests"])
                            print(json.dumps(record, separators=(",", ":")), file=out, flush=True)
                            print(cache, rep, rate, name, round(record["metrics"]["interior_tok_s"], 1), flush=True)


def jain(speeds):
    return sum(speeds)**2 / (len(speeds)*sum(s*s for s in speeds))


def fairness(rows):
    # Compare class-average per-request generation rates, not arrival counts.
    speeds = [mean(1000/q["tpot_ms"] for q in rows if q["length"] == n) for n in LENGTHS]
    return jain(speeds)


def summarize(meta, records):
    cells = {}
    for r in records:
        key = r["cache"], r["rate"], r["repeat"], r["version"]
        if key in cells or len(r["rows"]) != meta["requests"]:
            raise ValueError("duplicate run or incomplete drain")
        cells[key] = r
    for cache in ("off", "shared"):
        for rate in meta["rates"]:
            groups = {}
            for ver in ("base", "final"):
                if any((cache, rate, rep, ver) not in cells for rep in range(meta["repeats"])):
                    raise ValueError("missing paired run")
                groups[ver] = [cells.pop((cache, rate, rep, ver)) for rep in range(meta["repeats"])]
            for a, b in zip(groups["base"], groups["final"]):
                def signature(run):
                    return [(q["request_id"], q["length"], q["arrival_ms"], q["tokens"]) for q in run["rows"]]
                if signature(a) != signature(b):
                    raise ValueError("different arrivals or outputs")
            for ver, group in groups.items():
                rows = [q for r in group for q in r["rows"]]
                for length in (0, *LENGTHS):
                    subset = [q for q in rows if not length or q["length"] == length]
                    item = dict(cache=cache, rate=rate, version=ver, length=length or "all", n=len(subset))
                    for field in ("ttft_ms", "tpot_ms", "latency_ms"):
                        for p in (50, 95, 99):
                            item[f"{field}_p{p}"] = round(percentile([q[field] for q in subset], p/100), 3)
                    gaps = [b-a for q in subset for a, b in zip(q["token_times_ms"], q["token_times_ms"][1:])]
                    item["itl_p99_ms"] = round(percentile(gaps, .99), 3)
                    item["max_ttft_ms"] = round(max(q["ttft_ms"] for q in subset), 3)
                    item["jain_requests"] = round(jain([1000/q["tpot_ms"] for q in subset]), 6)
                    item["jain"] = "" if length else round(fairness(rows), 6)
                    for field in ("interior_tok_s", "backlogged_fraction", "full_tok_s"):
                        item[field] = "" if length else round(median(r["metrics"][field] for r in group), 5)
                    yield item
    if cells:
        raise ValueError("unmatched run")


def saturation(records):
    # Require persistent backlog in every paired window at both highest rates.
    result = {}
    for cache in ("off", "shared"):
        runs = [r for r in records if r["cache"] == cache]
        rates = sorted({r["rate"] for r in runs})[-2:]
        busy = [r for r in runs if r["rate"] in rates]
        if len(rates) < 2 or any(r["metrics"]["backlogged_fraction"] < .9 for r in busy):
            result[cache] = None
            continue
        result[cache] = dict(rates=rates)
        for v in ("base", "final"):
            result[cache][v] = round(median(r["metrics"]["interior_tok_s"] for r in busy
                                            if r["version"] == v), 3)
    return result


def report(path):
    with gzip.open(path, "rt", encoding="utf8") as src:
        meta = json.loads(next(src))
        records = list(map(json.loads, src))
        rows = list(summarize(meta, records))
    meta.pop("prompts")
    meta["saturation_tok_s"] = saturation(records)
    meta["runs"] = [{k: v for k, v in r.items() if k != "rows"} for r in records]
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    with path.with_suffix(".csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "final", "model", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--rates", nargs="+", type=int, default=[6, 48, 128])
    p.add_argument("--requests", type=int, default=48)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=1182)
    p.add_argument("--target-us", type=int, default=65000)
    p.add_argument("--mask", type=lambda s: int(s, 0), default=0x55)
    args = p.parse_args()
    if (args.requests < 24 or args.requests % 3 or min(args.rates) <= 0 or
            len(set(args.rates)) != len(args.rates) or min(args.repeats, args.target_us, args.mask) < 1):
        p.error("need balanced classes, positive distinct rates and positive repeats, target and mask")
    run(args)
    report(args.output)
