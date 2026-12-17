"""Compare fresh-process SmolLM2 online quantization and MPFQ0002 loading."""
import argparse
import csv
import itertools
import math
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks"
SOURCE = ROOT / "int4-objective"
NAMES = ("g64", "mix_low", "mix_mid", "mix_high")
MODES = ("online", "offline")
FIELDS = ("file_bytes", "packed_bytes", "load_peak", "first_peak", "load_ms",
          "first_ms", "total_ms", "token")
TRIALS = 6


def write(path, rows):
    with path.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure(build, model, out, weights):
    suffix = ".exe" if os.name == "nt" else ""
    quant = build / "examples" / ("tinyinfer_mpfx_quantize" + suffix)
    bench = build / "benchmarks" / ("tinyinfer_checkpoint_bench" + suffix)
    weights.mkdir(parents=True, exist_ok=True)
    rows, checks = [], []
    samples = SOURCE / "samples.txt"
    for name in NAMES:
        plan = (out if name == "g64" else SOURCE) / (name + ".plan")
        packed = weights / (name + ".mpfq")
        print("Exporting", name, flush=True)
        subprocess.run([quant, model, packed, "--int4-plan", plan], check=True)
        # Warm the file cache, then alternate launch order. No shared process state.
        for trial in range(-1, TRIALS):
            for slot, mode in enumerate(MODES if trial % 2 == 0 else reversed(MODES)):
                args = [model, samples, plan] if mode == "online" else [packed, samples]
                raw = subprocess.check_output([bench, "deploy", *args], text=True).strip().split(",")
                if len(raw) != len(FIELDS):
                    raise ValueError("invalid deployment measurement")
                if trial >= 0:
                    rows.append(dict(name=name, trial=trial, slot=slot, mode=mode, **dict(zip(FIELDS, raw))))
        write(out / "load.csv", rows)
        print("Verifying logits", name, flush=True)
        result = subprocess.check_output([bench, "verify-mixed", model, packed, plan, samples], text=True)
        for text, steps, vocab in csv.reader(result.splitlines()):
            checks.append(dict(name=name, text=text, identical_positions=steps, vocab=vocab))
        write(out / "logits.csv", checks)


def summarize(out):
    def read(file):
        with (out / file).open(encoding="ascii") as f:
            return list(csv.DictReader(f))
    checks, rows = read("logits.csv"), read("load.csv")
    texts = [s.split()[1] for s in (SOURCE / "samples.txt").read_text().splitlines() if s.startswith("text ")]
    if [(r["name"], r["text"]) for r in checks] != list(itertools.product(NAMES, texts)) or any(
            (r["identical_positions"], r["vocab"]) != ("65", "49152") for r in checks):
        raise ValueError("incomplete logits verification")
    if len(rows) != len(NAMES)*len(MODES)*TRIALS:
        raise ValueError("missing measurements")
    summary = []
    for name in NAMES:
        pair = [r for r in rows if r["name"] == name]
        if len({(r["packed_bytes"], r["token"]) for r in pair}) != 1:
            raise ValueError("first token or packed size mismatch")
        plan = (out if name == "g64" else SOURCE) / (name + ".plan")
        cap = int(plan.read_text().split()[2])
        for r in pair:
            if (int(r["packed_bytes"]) != cap or
                    any(not math.isfinite(float(r[k])) or float(r[k]) <= 0
                        for k in ("load_ms", "first_ms", "total_ms")) or
                    not math.isclose(float(r["total_ms"]), float(r["load_ms"]) + float(r["first_ms"]),
                                     rel_tol=1e-8)):
                raise ValueError("invalid deployment metrics")
            # SmolLM2 has 30 masks and retains its FP32 embedding and norms.
            if r["mode"] == "offline" and int(r["file_bytes"]) != cap + 4*576*(49152+61) + 94:
                raise ValueError("unexpected MPFQ0002 size")
        for i, mode in enumerate(MODES):
            runs = [r for r in pair if r["mode"] == mode]
            if [(int(r["trial"]), int(r["slot"])) for r in runs] != [(t, (t+i)%2) for t in range(TRIALS)]:
                raise ValueError("invalid paired trial order")
            entry = dict(name=name, mode=mode)
            for key in FIELDS[:-1]:
                value = statistics.median(float(r[key]) for r in runs)
                if key.endswith("_ms"):
                    entry[key] = round(value, 3)
                else:
                    entry[key+"_MiB"] = round(value/2**20, 3)
            summary.append(entry)
    write(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.build or args.model or args.weights:
        if not (args.build and args.model and args.weights):
            parser.error("measurement requires --build, --model and a fresh --weights directory")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "g64.plan").write_text("64 30 75644928 0\n", encoding="ascii")
        measure(args.build, args.model, args.out, args.weights)
    summarize(args.out)
