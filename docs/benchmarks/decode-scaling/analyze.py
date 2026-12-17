"""Summarize K4 decode timing and select per-projection teams for SmolLM2-135M."""
import csv
import itertools
import math
import sys
from pathlib import Path
from statistics import median


ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
TEAMS = (1, 2, 3, 4, 6, 8, 9, 12, 16)
TEXTS = ("english", "chinese", "python")
TILES = dict(query=9, key=3, value=3, output=9, up=24, gate=24, down=9, head=768)


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii", newline="") as stream:
        return list(csv.DictReader(stream))


def stats(rows, key, **conditions):
    samples = sorted(float(row[key]) for row in rows if all(row[k] == str(v) for k, v in conditions.items()))
    if not samples or not all(math.isfinite(x) and x >= 0 for x in samples):
        raise ValueError(f"invalid data for {key} {conditions}")
    return median(samples), samples[math.ceil(.95 * len(samples)) - 1]


def validate(rows, trials, policies):
    expected = set(itertools.product(TEXTS, range(trials), policies))
    keys = {(r["text"], int(r["trial"]), r["policy"]) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("missing or duplicate decode runs")


def main():
    wake, bw, latency, sweep = map(read, ("wake", "bandwidth", "latency", "sweep"))
    validate(sweep, 3, list(map(str, TEAMS)))
    print("team hot_last_us(p50,p95) hot_join_us(p50) idle_last_us(p50,p95) idle_join_us(p50) read_GB_s")
    for n in TEAMS:
        values = []
        for idle in (0, 2):
            values.extend(stats(wake, "last_worker_us", team=n, idle_ms=idle))
            values.append(stats(wake, "join_us", team=n, idle_ms=idle)[0])
        values.append(stats(bw, "GB_s", team=n)[0])
        print(n, *(f"{v:.2f}" for v in values))
    print("KiB ns_per_dependent_load")
    for size in sorted({int(r["KiB"]) for r in latency}):
        print(size, round(stats(latency, "ns_per_load", KiB=size)[0], 2))
    print("team median_decode_ms", *TILES)
    times = {}
    for n in TEAMS:
        times[n] = {p: stats(sweep, p, policy=n)[0] for p in TILES}
        print(n, round(stats(sweep, "decode_ms", policy=n)[0], 3),
              *(f"{t:.4f}" if n <= TILES[p] else "-" for p, t in times[n].items()))
    selected = [min((n for n in TEAMS if n <= cap), key=lambda n: times[n][p]) for p, cap in TILES.items()]
    print("candidate:", *selected)
    for report, steps in (("verify", 8), ("long", 64)):
        if not (ROOT / (report + ".csv")).exists():
            continue
        print("decode steps", steps)
        verify = read(report)
        validate(verify, 6, ["hybrid", "manual"])
        pairs = {(r["text"], r["trial"], r["policy"]): float(r["decode_ms"]) for r in verify}
        ratios = [v/pairs[t,i,"manual"] for (t,i,m), v in pairs.items() if m == "hybrid"]
        for name in ("hybrid", "manual"):
            ms, p95 = stats(verify, "decode_ms", policy=name)
            print(name, "median_ms", round(ms, 4), "p95_ms", round(p95, 4), "tok/s", round(1000/ms, 2))
        print("paired median speedup", round(median(ratios), 4), "wins", sum(x > 1 for x in ratios))
    if (ROOT / "llc.csv").exists():
        for row in read("llc"):
            misses = int(row["misses"])
            print(row["policy"], "LLC misses/step", round(misses / 64),
                  "miss %", round(100 * misses / int(row["references"]), 2),
                  "CPU ms/step", round(float(row["cpu_ms"]) / 64, 2))


if __name__ == "__main__":
    main()
