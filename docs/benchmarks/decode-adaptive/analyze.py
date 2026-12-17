"""Check paired dispatch measurements and summarize per-step costs."""
import csv
import itertools
import math
import sys
from pathlib import Path
from statistics import median


ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
POLICIES = ("blocking", "fixed", "adaptive")
TEAMS = (2, 4, 6, 9, 16)


def read(name, keys, dimensions, metrics):
    data = {}
    with (ROOT / (name + ".csv")).open(encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            sample = tuple(float(row[k]) for k in metrics)
            if key in data or not all(math.isfinite(v) and v >= 0 for v in sample):
                raise ValueError(f"duplicate or invalid {name} sample {key}")
            data[key] = sample
    expected = set(itertools.product(*(map(str, d) for d in dimensions)))
    if data.keys() != expected:
        raise ValueError(f"incomplete {name} measurements")
    return data


cases = (("english", "chinese", "python"), range(6), POLICIES)
key = ("text", "trial", "policy")
decode = read("decode", key, cases, ("decode_ms", "cpu_ms"))
model = read("model-wake", key, cases, ("submissions_per_step", "last_worker_us", "worker_budget_us"))
print("policy median_ms tok/s cpu_ms last_worker_us budget_us")
for p in POLICIES:
    timings = [v for (_, _, policy), v in decode.items() if policy == p]
    profile = [v for (_, _, policy), v in model.items() if policy == p]
    if any(ms <= 0 or cpu <= 0 for ms, cpu in timings):
        raise ValueError("invalid timing")
    for count, last, budget in profile:
        if count != 121 or last <= 0 or budget > 40:
            raise ValueError("unexpected joint SmolLM2 profile")
        if (p == "fixed" and budget != 40) or (p == "blocking" and budget != 0):
            raise ValueError("baseline budget mismatch")
    ms, cpu = map(median, zip(*timings))
    _, last, budget = map(median, zip(*profile))
    print(p, *(f"{v:.3f}" for v in (ms, 1000/ms, cpu, last, budget)))

for ref in ("fixed", "blocking"):
    pairs = [(decode[t, i, ref], v) for (t, i, p), v in decode.items() if p == "adaptive"]
    print("adaptive vs", ref)
    for col, name in enumerate(("wall", "cpu")):
        ratios = [a[col] / b[col] for b, a in pairs]
        print(name, "paired median ratio", round(median(ratios), 4), "lower", sum(x < 1 for x in ratios))

wake = read("wake", ("team", "idle_ms", "policy", "round", "trial"),
            (TEAMS, (0, 2), POLICIES, range(3), range(40)), ("last_worker_us", "join_us"))
print("team idle_ms blocking_last blocking_join fixed_last fixed_join adaptive_last adaptive_join (us)")
for n, idle in itertools.product(TEAMS, (0, 2)):
    values = [median(v[i] for k, v in wake.items() if k[:3] == (str(n), str(idle), p))
              for p in POLICIES for i in (0, 1)]
    print(n, idle, *(f"{v:.2f}" for v in values))
