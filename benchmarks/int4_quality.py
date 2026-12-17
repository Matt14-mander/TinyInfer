"""Reproduce P10.6.1 with the frozen P10.1 samples and a local SmolLM2 tokenizer."""
import argparse
import csv
import itertools
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "docs/benchmarks/int8-quality"
BASE = "w8a8"
ORDER = (BASE, "g128", "g32_both", "g64_head", "g128_attn", "g32", "g64_both",
         "g128_head", "g32_attn", "g64", "g128_both", "g32_head", "g64_attn")
MEMORY = "mode,packed_bytes,model_bytes,workspace_bytes,vnni,working_set,private_bytes,peak_working_set"


def frozen_texts(folder=FROZEN):
    texts = {}
    for line in (folder / "samples.txt").read_text(encoding="ascii").splitlines():
        kind, name, *ids = line.split()
        if kind == "text":
            texts[name] = list(map(int, ids))
    return texts


TEXTS = frozen_texts()


def measure(exe, model, folder, order=ORDER, plans=None, inputs=FROZEN):
    for name in order:
        dest = folder / name
        dest.mkdir(parents=True, exist_ok=True)
        print("Measuring", name, flush=True)
        command = [exe, model / "model.mpf", inputs / "samples.txt", "sweep", name, dest]
        if plans and name in plans:
            command.append(plans[name])
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        (dest / "memory.csv").write_text(MEMORY + "\n" + result.stdout, encoding="ascii")


def read(path):
    with path.open(encoding="ascii", newline="") as stream:
        return list(csv.DictReader(stream))


def combine(raw, folder, order=ORDER):
    folder.mkdir(parents=True, exist_ok=True)
    for filename in ("memory", "decode", "chat", "logits", "loss"):
        modes = order[1:] if filename in ("decode", "logits") else order
        records = [dict(variant=mode, **row) for mode in modes
                   for row in read(raw / mode / (filename + ".csv"))]
        with (folder / (filename + ".csv")).open("w", encoding="ascii", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def index(rows, fields, expected):
    table = {tuple(row[k] for k in fields): row for row in rows}
    if len(rows) != len(table) or set(table) != set(expected):
        raise ValueError(f"missing, extra or duplicate samples for {fields}")
    return table


def finite(x):
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("nonfinite measurement")
    return value


def ppl(values):
    return math.exp(statistics.mean(finite(v["nll"]) for v in values))


def quality(samples, reference, tokenizer, prompts, eos, texts=TEXTS):
    expected = [(t, str(i)) for t, ids in texts.items() for i in range(1, len(ids))]
    losses = index(samples["loss"], ("text", "position"), expected)
    for (t, i), row in losses.items():
        if int(row["target"]) != texts[t][int(i)] or finite(row["nll"]) < 0:
            raise ValueError("unexpected target or NLL")
    if not reference:
        reference.update(losses)
    data = {"ppl": ppl(losses.values())}
    for t in texts:
        data[t] = ppl(v for (doc, _), v in losses.items() if doc == t)
    data[f"top1_{len(losses)}"] = sum(v["top1"] == reference[k]["top1"] for k, v in losses.items())
    answers = {k: [] for k in prompts}
    for row in samples["chat"]:
        ids = answers[row["prompt"]]
        if int(row["step"]) != len(ids) or len(ids) >= 32 or eos in ids:
            raise ValueError("invalid generation order")
        ids.append(int(row["token"]))
    if any(not ids or (len(ids) != 32 and ids[-1] != eos) for ids in answers.values()):
        raise ValueError("truncated generation")
    decoded = {k: tokenizer.decode(v, skip_special_tokens=True) for k, v in answers.items()}
    labeled = {k: answer for k, (_, answer) in prompts.items() if answer}
    data[f"exact_{len(labeled)}"] = sum(
        decoded[k].strip().rstrip(".!").casefold() == answer.casefold()
        for k, answer in labeled.items())
    return data, decoded, losses


def comparison(samples, name, reference, losses, baselines, texts=TEXTS):
    trials = index(samples["decode"], ("text", "trial", "mode"),
                   itertools.product(texts, ("0", "1"), (BASE, name)))
    pairs = []
    for t, i in itertools.product(texts, ("0", "1")):
        rows = [trials[t, i, mode] for mode in (BASE, name)]
        pair = tuple(finite(v["decode_ms"]) for v in rows)
        if min(pair) <= 0 or {v["slot"] for v in rows} != {"0", "1"}:
            raise ValueError("invalid Decode pair")
        pairs.append(pair)
        baselines.append(pair[0])
    logits = index(samples["logits"], ("text", "step"),
                   itertools.product(texts, map(str, range(65))))
    for (text, step), row in logits.items():
        position = text, str(32 + int(step))
        if (int(row["vocab"]) != 49152 or row["w8_top1"] != reference[position]["top1"]
                or row["w4_top1"] != losses[position]["top1"]):
            raise ValueError(f"misaligned teacher forcing for {name} {position}")
    vals = list(logits.values())
    metrics = dict(decode_ms=statistics.median(b for a, b in pairs),
                paired_w8_ms=statistics.median(a for a, b in pairs),
                speedup=statistics.median(a/b for a, b in pairs), wins=sum(a > b for a, b in pairs),
                mae=statistics.mean(finite(v["mae"]) for v in vals),
                rmse=math.sqrt(statistics.mean(finite(v["rmse"])**2 for v in vals)),
                max_abs=max(finite(v["max_abs"]) for v in vals),
                cosine=statistics.mean(finite(v["cosine"]) for v in vals))
    metrics[f"top1_{len(vals)}"] = sum(v["w8_top1"] == v["w4_top1"] for v in vals)
    return metrics


def summarize(model, folder, order=ORDER, inputs=FROZEN):
    texts = frozen_texts(inputs)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    eos = json.loads((model / "config.json").read_text(encoding="utf-8"))["eos_token_id"]
    prompts = json.loads((inputs / "inputs.json").read_text(encoding="utf-8"))["chats"]
    records = {key: read(folder / (key + ".csv")) for key in ("memory", "decode", "logits", "loss", "chat")}
    for key, data in records.items():
        expected = order[1:] if key in ("decode", "logits") else order
        if {r["variant"] for r in data} != set(expected):
            raise ValueError(f"unexpected variant list in {key}")
    reference, answers, rows, baselines = {}, {}, [], []
    display = ([BASE] + [f"g{g}{s}" for g in (128, 64, 32) for s in ("", "_head", "_attn", "_both")]
               if order == ORDER else order)
    for name in display:
        samples = {key: [r for r in data if r["variant"] == name] for key, data in records.items()}
        mem, = samples["memory"]
        if mem["mode"] != name:
            raise ValueError("wrong memory sample")
        row = {"mode": name}
        for key in ("packed_bytes", "model_bytes", "working_set", "private_bytes", "peak_working_set"):
            row[key + "_MiB"] = int(mem[key])/2**20 if mem[key] else ""
        metrics, answers[name], losses = quality(samples, reference, tokenizer, prompts, eos, texts)
        row.update(metrics)
        if name != BASE:
            row.update(comparison(samples, name, reference, losses, baselines, texts))
        rows.append(row)
    rows[0].update(decode_ms=statistics.median(baselines), paired_w8_ms="", speedup=1, wins="",
                   mae=0, rmse=0, max_abs=0, cosine=1)
    rows[0][f"top1_{65*len(texts)}"] = 65*len(texts)
    for row in rows:
        row["tok_s"] = 1000/row["decode_ms"]
    with (folder / "summary.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    (folder / "answers.json").write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--exe", type=Path, help="run measurements before analysis")
    args = parser.parse_args()
    if args.exe:
        args.folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.folder) as tmp:
            measure(args.exe, args.model, Path(tmp))
            combine(Path(tmp), args.folder)
    summarize(args.model, args.folder)
