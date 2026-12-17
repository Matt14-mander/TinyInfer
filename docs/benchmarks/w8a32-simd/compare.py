"""Summarize --offline runs and compare their raw FP32 logits to P10.2."""

import argparse
import csv
import math
import struct
from pathlib import Path
from statistics import median


def compare(reference, candidate, vocab):
    size = 4 * vocab
    if len(reference) != 54 * size or len(candidate) != len(reference):
        raise ValueError("expected 54 full vocabulary vectors")
    maximum = total = matches = 0
    for offset in range(0, len(reference), size):
        x = struct.unpack_from(f"<{vocab}f", reference, offset)
        y = struct.unpack_from(f"<{vocab}f", candidate, offset)
        matches += max(range(vocab), key=x.__getitem__) == max(range(vocab), key=y.__getitem__)
        for a, b in zip(x, y):
            error = abs(a - b)
            if not math.isfinite(error):
                raise ValueError("non-finite logits")
            maximum = max(maximum, error)
            total += error
    print(f"top1={matches}/54 max={maximum:.8g} mae={total/(54*vocab):.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--tiles", type=Path)
    parser.add_argument("--dumps", type=Path, help="directory with ab103-<run>.bin")
    parser.add_argument("--vocab", type=int, default=49152)
    args = parser.parse_args()
    with args.results.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    runs = {(r["run"], r["variant"]) for r in rows}
    expected = {(t, p, str(i)) for t in ("1", "16") for p in ("8", "32", "33") for i in range(5)}
    for run, variant in runs:
        samples = [(r["threads"], r["prompt"], r["trial"]) for r in rows
                   if (r["run"], r["variant"]) == (run, variant)]
        if set(samples) != expected or len(samples) != len(expected):
            raise ValueError(f"incomplete or duplicate samples for {variant} run {run}")
    print("threads variant prefill8 prefill32 prefill33 decode qkvo ffn head (ms)")
    for threads in ("1", "16"):
        for variant in ("base", "simd", "fma"):
            subset = [r for r in rows if r["threads"] == threads and r["variant"] == variant]
            prefill = [median(float(r["prefill_ms"]) for r in subset if r["prompt"] == p)
                       for p in ("8", "32", "33")]
            decode = [median(float(r[field]) for r in subset)
                      for field in ("decode_ms", "qkvo_ms", "ffn_ms", "head_ms")]
            print(threads, variant, *(f"{v:.3f}" for v in prefill + decode))
    if args.tiles:
        with args.tiles.open(newline="") as stream:
            tiles = list(csv.DictReader(stream))
        print("n m base simd fma (us)")
        for n in ("63", "1536"):
            for m in ("1", "3", "8", "32"):
                values = [median(float(r["us"]) for r in tiles if
                                 (r["n"], r["m"], r["variant"]) == (n, m, v))
                          for v in ("base", "simd", "fma")]
                print(n, m, *(f"{v:.3f}" for v in values))
    if args.dumps:
        data = {}
        for run, variant in sorted(runs):
            raw = (args.dumps / f"ab103-{run}.bin").read_bytes()
            if raw != data.setdefault(variant, raw):
                raise ValueError(f"inconsistent logits for {variant} run {run}")
        if data["base"] != data["simd"]:
            raise ValueError("default SIMD logits changed")
        compare(data["base"], data["fma"], args.vocab)


if __name__ == "__main__":
    main()
