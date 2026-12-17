"""Check paired dispatch measurements and summarize per-step costs."""
import csv
import itertools
import math
import sys
from pathlib import Path
from statistics import median


ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
POLICIES = ("baseline", "spin", "joint", "both")
TEAMS = (2, 4, 6, 9, 16)


def read(name, keys, dimensions, metrics):
    data = {}
    with (ROOT / (name + ".csv")).open(encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            sample = tuple(float(row[k]) for k in metrics)
            if key in data or not all(math.isfinite(v) and v > 0 for v in sample):
                raise ValueError(f"duplicate or invalid {name} sample {key}")
            data[key] = sample
    expected = set(itertools.product(*(map(str, d) for d in dimensions)))
    if data.keys() != expected:
        raise ValueError(f"incomplete {name} measurements")
    return data


wake = read("wake", ("team", "idle_ms", "spin_us", "round", "trial"),
            (TEAMS, (0, 2), (0, 40), range(4), range(40)), ("last_worker_us", "join_us"))
print("team idle_ms blocking_last blocking_join spin_last spin_join (us)")
for n, idle in itertools.product(TEAMS, (0, 2)):
    values = [median(v[i] for k, v in wake.items() if k[:3] == (str(n), str(idle), spin))
              for spin in ("0", "40") for i in (0, 1)]
    print(n, idle, *(f"{v:.2f}" for v in values))

decode = read("decode", ("text", "trial", "policy"),
              (("english", "chinese", "python"), range(4), POLICIES), ("decode_ms", "cpu_ms"))
print("policy wall_ms tok/s cpu_ms paired_speedup paired_cpu_ratio wins")
for policy in POLICIES:
    pairs = [(decode[t, r, "baseline"], v) for (t, r, p), v in decode.items() if p == policy]
    ms, cpu = (median(v[i] for _, v in pairs) for i in (0, 1))
    speed = median(b[0] / v[0] for b, v in pairs)
    cost = median(v[1] / b[1] for b, v in pairs)
    print(policy, f"{ms:.3f} {1000/ms:.2f} {cpu:.3f} {speed:.3f} {cost:.3f}",
          sum(v[0] < b[0] for b, v in pairs))

model = read("model-wake", ("text", "trial", "policy"),
             (("english", "chinese", "python"), range(4), POLICIES),
             ("submissions_per_step", "last_worker_us"))
print("policy submissions_per_step mean_last_worker_us (median across runs)")
for policy in POLICIES:
    samples = [v for (_, _, p), v in model.items() if p == policy]
    expected = 121 if policy in ("joint", "both") else 151
    if any(count != expected for count, _ in samples):
        raise ValueError("unexpected SmolLM2 dispatch count")
    print(policy, expected, round(median(v for _, v in samples), 3))
