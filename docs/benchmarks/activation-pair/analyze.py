"""Validate and summarize tinyinfer_activation_bench records (Python 3.9+)."""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import mean, median


def read(path, modes):
    times, profiles, errors = {}, {}, {}
    with path.open(encoding="ascii", newline="") as stream:
        for line, (kind, text, length, *data) in enumerate(csv.reader(stream), 1):
            key = (text, int(length))
            if kind == "error":
                step, vocab, *fields = data
                if int(vocab) != 49152 or len(fields) != 7:
                    raise ValueError("expected SmolLM2 logits")
                key += (int(step),)
                table = errors
            else:
                threads, trial, slot, mode, *fields = data
                expected_slot = (int(trial) % 2) ^ int(mode == modes[1])
                if int(slot) != expected_slot:
                    raise ValueError(f"unexpected order at line {line}")
                key += (int(threads), int(trial), mode)
                if kind == "profile":
                    key += (fields.pop(0),)
                    table = profiles
                elif kind == "time":
                    table = times
                else:
                    raise ValueError(f"unknown record at line {line}")
                if len(fields) != (6 if kind == "profile" else 2):
                    raise ValueError(f"bad timing at line {line}")
            values = tuple(map(float, fields))
            if key in table or not all(map(math.isfinite, values)):
                raise ValueError(f"duplicate or nonfinite record at line {line}")
            table[key] = values
    texts = ("english", "chinese", "python")
    lengths, threads = (8, 32, 64), (1, 16)
    cases = (texts, lengths, threads)
    if set(times) != set(itertools.product(*cases, range(4), modes)):
        raise ValueError("incomplete paired timing matrix")
    if set(profiles) != set(itertools.product(*cases, (4, 5), modes, ("prefill", "decode"))):
        raise ValueError("incomplete profile matrix")
    if set(errors) != set(itertools.product(texts, lengths, range(9))):
        raise ValueError("incomplete logit matrix")
    return times, profiles, errors


def report(path, layout):
    modes = ("panel64", "k4") if layout else ("w8a32", "w8a8")
    times, profiles, errors = read(path, modes)
    if layout and any(any(row[:4]) or row[-1] != row[-2] for row in errors.values()):
        raise ValueError("layout changed logits")
    print(path)
    print(f"threads length phase {modes[0]}_ms {modes[1]}_ms median_paired_speedup {modes[1]}_wins")
    for threads in (1, 16):
        for length in (8, 32, 64):
            for i, phase in enumerate(("prefill", "decode")):
                pairs = [(v[i], times[t, n, h, trial, modes[1]][i])
                         for (t, n, h, trial, mode), v in times.items()
                         if h == threads and n == length and mode == modes[0]]
                a, b = zip(*pairs)
                ratio = median(x/y for x, y in pairs)
                print(threads, length, phase, f"{median(a):.3f} {median(b):.3f} {ratio:.3f}",
                      sum(x > y for x, y in pairs))
    print("profiles (32 tokens): threads phase mode total qkvo ffn head quant attention (ms)")
    for threads, phase, mode in itertools.product((1,16), ("prefill", "decode"), modes):
        samples = [v for (_, n, h, _, m, p), v in profiles.items()
                   if n == 32 and h == threads and m == mode and p == phase]
        print(threads, phase, mode, *(f"{median(col):.4f}" for col in zip(*samples)))
    print("phase count mae rmse max_abs mean_relative_l2 mean_cosine top1_matches")
    for phase in ("prefill", "decode", "all"):
        rows = [v for (_, _, step), v in errors.items()
                if phase == "all" or (phase == "prefill") == (step == 0)]
        mae, rmse, peak, rel, cosine, a, b = zip(*rows)
        print(phase, len(rows), *(f"{x:.6f}" for x in (mean(mae), math.sqrt(mean(v*v for v in rmse)),
              max(peak), mean(rel), mean(cosine))), sum(x == y for x, y in zip(a, b)))
    if not layout:
        print("max_abs location", max(errors, key=lambda k: errors[k][2]))
    print("top1 differences", [k for k, v in errors.items() if v[-1] != v[-2]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--layout", action="store_true", help="compare W8A8 Panel64 and K4")
    args = parser.parse_args()
    for file in args.files:
        report(file, args.layout)
