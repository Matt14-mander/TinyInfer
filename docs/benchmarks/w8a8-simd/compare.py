"""Check --offline W8A8 dumps and report latency medians in milliseconds."""
import argparse
import csv
from pathlib import Path
from statistics import median


def check_dump(reference, candidate, vocab):
    size = 4 * vocab
    if len(reference) != 54 * size or len(candidate) != len(reference):
        raise ValueError("expected 54 full vocabulary FP32 outputs")
    for index in range(54):
        start = index * size
        if reference[start:start + size] != candidate[start:start + size]:
            threads = (1, 16)[index // 27]
            prompt = (8, 32, 33)[index // 9 % 3]
            raise ValueError(f"logits differ: threads={threads} prompt={prompt} step={index % 9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--dumps", type=Path, help="directory containing ab105-<run>.bin")
    parser.add_argument("--vocab", type=int, default=49152)
    args = parser.parse_args()
    with args.results.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = ("scalar", "avx2", "vnni")
    expected = {(t, p, str(i)) for t in ("1", "16") for p in ("8", "32", "33") for i in range(5)}
    runs = {row["run"] for row in rows}
    if {row["variant"] for row in rows} != set(names):
        raise ValueError("expected scalar, avx2 and vnni")
    if args.dumps:
        first = next(row["run"] for row in rows if row["variant"] == "scalar")
        reference = (args.dumps / f"ab105-{first}.bin").read_bytes()
    for run in sorted(runs, key=int):
        samples = [r for r in rows if r["run"] == run]
        keys = {(r["threads"], r["prompt"], r["trial"]) for r in samples}
        if keys != expected or len(samples) != len(expected) or len({r["variant"] for r in samples}) != 1:
            raise ValueError(f"incomplete or mixed run {run}")
        if args.dumps:
            check_dump(reference, (args.dumps / f"ab105-{run}.bin").read_bytes(), args.vocab)
    if args.dumps:
        print(f"{len(runs)} runs: all 54 outputs match scalar byte for byte")
    print("threads variant prefill8 prefill32 prefill33 decode qkvo ffn head (ms)")
    for threads in ("1", "16"):
        for variant in names:
            samples = [r for r in rows if r["variant"] == variant and r["threads"] == threads]
            prefill = [median(float(r["prefill_ms"]) for r in samples if r["prompt"] == p)
                       for p in ("8", "32", "33")]
            decode = [median(float(r[key]) for r in samples)
                      for key in ("decode_ms", "qkvo_ms", "ffn_ms", "head_ms")]
            print(threads, variant, *(f"{v:.3f}" for v in prefill + decode))


if __name__ == "__main__":
    main()
