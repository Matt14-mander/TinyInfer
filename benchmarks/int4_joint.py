"""Joint KL search for SmolLM2 G64 using the frozen P10.6.2 sensitivity prior."""
import argparse
from pathlib import Path
import subprocess

import int4_quality as quality
from int4_selective import KINDS, LAYERS, knapsack, write

PRIOR = quality.ROOT / "docs/benchmarks/int4-selective"
HEAD = 7 * LAYERS
BASE = 75644928
UNIT = 54 * 1024
BUDGETS = {"low": 76, "mid": 152, "high": 304}  # extra units after INT8 head


def prior():
    items = {}
    for row in quality.read(PRIOR / "sensitivity.csv"):
        if row["projection"] == "layer":
            continue
        i = HEAD if row["projection"] == "head" else 7*int(row["layer"]) + KINDS.index(row["projection"])
        items[i] = int(row["extra_bytes"]), quality.finite(row["kl"])
    if set(items) != set(range(HEAD+1)):
        raise ValueError("incomplete prior")
    return items


def mask(plan):
    return "".join("1" if i in plan else "0" for i in range(HEAD+1))


def packed(items, plan):
    return BASE + sum(items[i][0] for i in plan)


def fill(items, fixed, cap, bias=lambda i: 1.0):
    candidates = [(i, cost, score*bias(i)) for i, (cost, score) in items.items() if i not in fixed]
    _, chosen = knapsack(candidates, cap-packed(items, fixed))
    return fixed.union(chosen)


def search(items, cap, previous, evaluate, rounds=3, history=None):
    """Compare the additive solution and incremental restores, then reallocate locally."""
    head = frozenset([HEAD])
    if rounds < 1 or HEAD not in previous or packed(items, previous) > cap:
        raise ValueError("invalid search seed or round count")
    static = fill(items, head, cap)
    current = previous
    for step in range(rounds):
        candidates = [current, fill(items, current, cap)]
        if step == 0:
            candidates.append(static)
        # Unlock one third of the layers per move. Retain the rest of the current
        # solution and re-solve the residual budget with different projection priors.
        for j in range(3):
            fixed = head | frozenset(i for i in current if (i//7 + step) % 3 != j)
            for ffn in (False, True):
                candidates.append(fill(items, fixed, cap,
                                       lambda i: 3.0 if (i % 7 >= 4) == ffn else 1.0))
        if any(HEAD not in p or packed(items, p) > cap for p in candidates):
            raise ValueError("invalid candidate")
        unique = dict.fromkeys(candidates)
        best = min(unique, key=lambda p: (evaluate(p), packed(items, p)))
        if history is not None:
            history.append(dict(cap=cap, step=step+1, candidates=len(unique),
                                before=evaluate(current), after=evaluate(best),
                                restored=len(best-current), demoted=len(current-best)))
        if best == current:
            break
        current = best
    return static, current


def save(path, plan, cap):
    with path.open("w", encoding="ascii", newline="\n") as out:
        print(64, LAYERS, cap, int(HEAD in plan), file=out)
        for i in sorted(plan - {HEAD}):
            print(*divmod(i, 7), file=out)


def run(model, folder, exe):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    lines = (folder / "calibration.txt").read_text(encoding="utf-8").splitlines()
    if len(set(lines)) != len(lines) or not all(lines):
        raise ValueError("empty or repeated calibration")
    tokens = folder / "tokens.txt"
    tokens.write_text("".join(" ".join(map(str, tokenizer.encode(t, add_special_tokens=False).ids))
                              + "\n" for t in lines), encoding="ascii")
    items = prior()
    cache, trace, results, history = {}, [], [], []
    with subprocess.Popen([exe, model / "model.mpf", tokens, "64", "joint"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def evaluate(plan):
            if plan not in cache:
                bits = mask(plan)
                print(bits, file=proc.stdin, flush=True)
                size, value = proc.stdout.readline().split()
                kl = quality.finite(value)
                if int(size) != packed(items, plan) or kl < 0:
                    raise ValueError("inconsistent joint score or packed size")
                trace.append(dict(mask=bits, packed_bytes=size, kl=kl))
                cache[plan] = kl
            return cache[plan]

        if evaluate(frozenset(items)) > 1e-10:
            raise ValueError("full restoration does not match W8A8")
        current = frozenset([HEAD])
        for label, units in BUDGETS.items():
            cap = BASE + items[HEAD][0] + units*UNIT
            static, current = search(items, cap, current, evaluate, history=history)
            for prefix, plan in (("static", static), ("joint", current)):
                name = prefix + "_" + label
                save(folder / (name + ".plan"), plan, cap)
                results.append(dict(mode=name, cap=cap, packed_bytes=packed(items, plan),
                                    restored=len(plan)-1, kl=evaluate(plan)))
                print(results[-1], flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("probe failed")
    write(folder / "iterations.csv", history)
    write(folder / "trace.csv", trace)
    write(folder / "plans.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    run(args.model, args.folder, args.probe)
