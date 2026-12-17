"""Re-rank the frozen iterative G64 candidates with teacher-forced KL and NLL."""
import argparse
from pathlib import Path
import subprocess

import int4_quality as quality
from int4_joint import BASE, BUDGETS, HEAD, UNIT, mask, packed, prior, save
from int4_joint_eval import replay
from int4_selective import write

FROZEN = quality.ROOT / "docs/benchmarks/int4-joint"
WEIGHTS = {"kl": 0.0, "mix": 0.5}


def examples(ids):
    if not 6 <= len(ids) <= 65:
        raise ValueError("invalid calibration length")
    for i in (len(ids)//3, 2*len(ids)//3, len(ids)-1):
        yield ids[:i+1]  # the probe strips the last ID before Prefill


def prepare(model, folder):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    docs = (folder / "calibration.txt").read_text(encoding="utf-8").splitlines()
    rows = [row for t in docs for row in examples(tokenizer.encode(t, add_special_tokens=False).ids)]
    if not rows or len({tuple(r[:-1]) for r in rows}) != len(rows):
        raise ValueError("empty or duplicate contexts")
    (folder / "targets.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in rows),
                                        encoding="ascii")


def candidates():
    items = prior()
    trace = quality.read(FROZEN / "trace.csv")
    list(replay(items, trace))
    return {r["mask"]: int(r["packed_bytes"]) for r in trace}


def calibrate(exe, model, folder):
    rows = []
    with subprocess.Popen([exe, model / "model.mpf", folder / "targets.txt", "64", "labeled"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        for bits, expected in candidates().items():
            print(bits, file=proc.stdin, flush=True)
            reply = proc.stdout.readline().split()
            if len(reply) != 3:
                raise RuntimeError("missing or invalid labeled probe response")
            size, kl, nll = reply
            if int(size) != expected:
                raise ValueError("packed size changed")
            rows.append(dict(mask=bits, packed_bytes=size, kl=kl, nll=nll))
            print(len(rows), expected, kl, nll, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("labeled probe failed")
    write(folder / "scores.csv", rows)


def objective(row, weight):
    kl, nll = quality.finite(row["kl"]), quality.finite(row["nll"])
    if min(kl, nll) < 0 or not 0 <= weight <= 1:
        raise ValueError("invalid loss or weight")
    return (1-weight)*kl + weight*nll


def select(folder, create=False):
    expected = candidates()
    scores = quality.read(folder / "scores.csv")
    quality.index(scores, ("mask",), [(bits,) for bits in expected])
    items = prior()
    for r in scores:
        bits = r["mask"]
        objective(r, 0.5)
        if (int(r["packed_bytes"]) != expected[bits] or
                (bits == mask(items) and float(r["kl"]) > 1e-10)):
            raise ValueError("bad calibration reference or size")
    plans, summary = {}, []
    for label, units in BUDGETS.items():
        cap = BASE + items[HEAD][0] + units*UNIT
        pool = [r for r in scores if int(r["packed_bytes"]) == cap]
        for key, weight in WEIGHTS.items():
            row = min(pool, key=lambda r: (objective(r, weight), r["mask"]))
            plan = {i for i, bit in enumerate(row["mask"]) if bit == "1"}
            if HEAD not in plan or packed(items, plan) != cap:
                raise ValueError("wrong restoration budget")
            name = key + "_" + label
            path = folder / (name + ".plan")
            if create:
                save(path, plan, cap)
            header, *lines = path.read_text().splitlines()
            if (header != f"64 {HEAD//7} {cap} 1" or
                    lines != [f"{i//7} {i%7}" for i in sorted(plan - {HEAD})]):
                raise ValueError("plan mismatch")
            plans[name] = path
            summary.append(dict(mode=name, packed_bytes=cap, restored=len(plan)-1,
                                kl=row["kl"], nll=row["nll"], mix=objective(row, .5)))
    write(folder / "plans.csv", summary)
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    prepare(args.model, args.folder)
    calibrate(args.probe, args.model, args.folder)
    select(args.folder, create=True)
