"""Evaluate frozen G64 KL and KL+NLL plans on the same independent inputs."""
import argparse
import itertools
import json
import math
import statistics
import subprocess
from pathlib import Path
import tempfile

import int4_quality as quality
from int4_joint import BUDGETS
from int4_joint_eval import held_out, prepare
from int4_objective import FROZEN, select
from int4_selective import write


def unique(plans):
    seen, aliases = {}, []
    for name, path in plans.items():
        actual = seen.setdefault(path.read_text(), name)
        aliases.append(dict(mode=name, measured=actual))
    return tuple(seen.values()), aliases


def generation(folder, order, eos):
    """Track completion and repetition independently of the labeled answers."""
    prompts = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))["chats"]
    tokens = {(m, k): [] for m in order for k in prompts}
    for row in quality.read(folder / "chat.csv"):
        ids = tokens[row["variant"], row["prompt"]]
        ids.append(int(row["token"]))
    summary = []
    for name in order:
        lengths, ended, total, repeated = [], 0, 0, 0
        for key in prompts:
            ids = tokens[name, key]
            if ids[-1] == eos:
                ended += 1
                ids = ids[:-1]
            lengths.append(len(ids))
            grams = [tuple(ids[i:i+4]) for i in range(len(ids)-3)]
            total += len(grams)
            repeated += len(grams) - len(set(grams))
        summary.append(dict(mode=name, ended=ended, mean_tokens=statistics.mean(lengths),
                            repeated_4grams=repeated, total_4grams=total,
                            repetition=repeated/total if total else 0))
    write(folder / "generation.csv", summary)


def paired_losses(folder, aliases):
    """Check whether any single document reverses the mean NLL difference."""
    measured = {row["mode"]: row["measured"] for row in aliases}
    losses = {(r["variant"], r["text"], int(r["position"])): quality.finite(r["nll"])
              for r in quality.read(folder / "loss.csv")}
    texts = quality.frozen_texts(folder)
    rows = []
    for label in BUDGETS:
        kl, mix = measured["kl_" + label], measured["mix_" + label]
        delta = {key: [losses[mix, key, i] - losses[kl, key, i] for i in range(1, len(ids))]
                 for key, ids in texts.items()}
        for key, values in delta.items():
            other = [x for doc, ds in delta.items() if doc != key for x in ds]
            rows.append(dict(budget=label, text=key, targets=len(values),
                             delta_nll=statistics.mean(values),
                             leave_out_ppl_ratio=math.exp(statistics.mean(other))))
    write(folder / "paired_losses.csv", rows)


def rotation(folder, order):
    count = len(order)
    trials = [(text, str(i)) for text in quality.TEXTS for i in range(count)]
    rows = quality.index(quality.read(folder / "rotate.csv"), ("text", "trial", "mode"),
                         itertools.product(quality.TEXTS, map(str, range(count)), order))
    times, summary = {}, []
    for i, name in enumerate(order):
        values = []
        for text, trial in trials:
            row = rows[text, trial, name]
            ms = quality.finite(row["decode_ms"])
            if ms <= 0 or int(row["slot"]) != (i-int(trial)) % count:
                raise ValueError("bad rotation")
            values.append(ms)
        times[name] = values
        median = statistics.median(values)
        ratios = [a/b for a, b in zip(times[quality.BASE], values)]
        summary.append(dict(mode=name, decode_ms=median, tok_s=1000/median,
                            speedup=statistics.median(ratios), wins=sum(x > 1 for x in ratios)))
    write(folder / "timing.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--rotate", type=Path, help="run only the same-process timing with this executable")
    args = parser.parse_args()
    folder = args.folder
    plans = select(folder)
    modes, aliases = unique(plans)
    order = (quality.BASE, *modes)
    write(folder / "measurements.csv", aliases)
    if args.exe:
        prepare(args.model, folder, FROZEN)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            quality.measure(args.exe, args.model, Path(tmp), order, plans, folder)
            quality.combine(Path(tmp), folder, order)
    bench = args.rotate or args.exe
    if bench:
        with (folder / "rotate.csv").open("wb") as out:
            subprocess.run([bench, args.model / "model.mpf", quality.FROZEN / "samples.txt",
                            "rotate", *(plans[m] for m in modes)], stdout=out, check=True)
    rotation(folder, order)
    sizes = {r["mode"]: r["packed_bytes"] for r in quality.read(folder / "plans.csv")}
    for row in quality.read(folder / "memory.csv"):
        if row["mode"] in sizes and sizes[row["mode"]] != row["packed_bytes"]:
            raise ValueError("incorrect measured budget")
    quality.summarize(args.model, folder, order, folder)
    held_out(folder, order)
    paired_losses(folder, aliases)
    eos = json.loads((args.model / "config.json").read_text(encoding="utf-8"))["eos_token_id"]
    generation(folder, order, eos)


if __name__ == "__main__":
    main()
