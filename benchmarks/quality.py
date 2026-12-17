"""Compare CPU weight configurations or dynamic W8A8 with the local SmolLM2 tokenizer."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CHATS = {
    "capital": ("What is the capital of France? Reply with just the city name.", "Paris"),
    "extract": ("Nora took the train to Bristol on Tuesday. Which day did she travel? Reply with only the day.", "Tuesday"),
    "math": ("A jar has 12 marbles. I remove 5. How many remain? Reply with a single digit.", "7"),
    "translate": ("Translate 'good morning' into French. Reply with the translation only.", "Bonjour"),
    "explain": ("In one short sentence, explain why ice floats on water.", None),
}


def prepare(model, out):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    def read(name):
        return (ROOT / name).read_text(encoding="utf-8")
    texts = {
        "english": read("README.md").split("## Current development stage")[0].split("\n\n", 1)[1].strip(),
        "chinese": read("miniprefix/README.md").split("## 当前开发阶段")[0].split("\n\n", 1)[1].strip(),
        "python": read("miniprefix/tools/prepare_model.py").split("    if (c.get")[0].strip(),
    }
    lines = []
    for name, text in texts.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        lines.append(f"text {name} " + " ".join(map(str, ids)))
    for name, (prompt, _) in CHATS.items():
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
        lines.append(f"chat {name} " + " ".join(map(str, ids)))
    (out / "samples.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    (out / "inputs.json").write_text(json.dumps({"texts": texts, "chats": CHATS},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    return tokenizer


def summarize(out, tokenizer, w8a8=False):
    data = {}
    answers = {}
    for line in (out / "raw.txt").read_text(encoding="ascii").splitlines():
        name, kind, *values = line.split()
        row = data.setdefault(name, {"texts": {}, "times": {}, "correct": 0})
        if kind == "bytes":
            row["packed"], row["total"] = map(int, values)
        elif kind == "text":
            key, count, loss, matches = values
            row["texts"][key] = (int(count), float(loss), int(matches))
        elif kind == "time":
            row["times"][int(values[0])] = tuple(map(float, values[1:]))
        elif kind == "chat":
            key = values[0]
            text = tokenizer.decode(list(map(int, values[1:])), skip_special_tokens=True)
            answers.setdefault(name, {})[key] = text
            expected = CHATS[key][1]
            if expected and text.strip().rstrip(".!").casefold() == expected.casefold():
                row["correct"] += 1
    trials = 6 if w8a8 else 7
    expected = {"fp32", "w8a32", "w8a8"} if w8a8 else {"fp32"} | {
        f"g{group}_{head}" for group in (32, 64, 128) for head in ("i8", "fp")}
    if set(data) != expected:
        raise ValueError("incomplete variants")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "tokens", "ppl", "english", "chinese", "python", "top1_agreement",
                         "correct_of_4", "prefill_ms", "decode_ms", "speed_vs_fp", "speed_vs_p10",
                         "packed_MiB", "total_MiB"])
        for name, row in data.items():
            times = row["times"]
            if len(times) != trials or len(row["texts"]) != 3 or set(answers[name]) != set(CHATS):
                raise ValueError(f"incomplete records for {name}")
            count, loss, matches = map(sum, zip(*row["texts"].values()))
            ppls = [math.exp(l/n) for n, l, _ in (row["texts"][k] for k in ("english", "chinese", "python"))]
            speed = [median(data[base]["times"][i][1]/times[i][1] for i in range(trials))
                     for base in ("fp32", "w8a32" if w8a8 else "g128_i8")]
            metrics = [math.exp(loss/count), *ppls, matches/count, row["correct"],
                       *map(median, zip(*times.values())), *speed, row["packed"]/2**20, row["total"]/2**20]
            writer.writerow([name, count, *(round(x, 6) for x in metrics)])
    (out / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--w8a8", action="store_true", help="compare FP32, W8A32 and W8A8")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tok = prepare(args.model, args.output)
    with (args.output / "raw.txt").open("w", encoding="ascii") as stream:
        cmd = [args.exe, args.model / "model.mpf", args.output / "samples.txt"]
        if args.w8a8:
            cmd.append("--w8a8")
        subprocess.run(cmd, stdout=stream, check=True)
    summarize(args.output, tok, args.w8a8)
