"""Frozen out-of-sample comparison of additive and iterative G64 plans."""
import argparse
import json
import re
from pathlib import Path
import tempfile

import int4_quality as quality
from int4_joint import BUDGETS, HEAD, packed, prior, mask, search, UNIT, BASE
from int4_selective import write


def prepare(model, folder, source=quality.FROZEN):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    inputs = json.loads((source / "inputs.json").read_text(encoding="utf-8"))
    extra = json.loads((folder / "extra.json").read_text(encoding="utf-8"))
    lines = (source / "samples.txt").read_text(encoding="ascii").splitlines()
    for kind in ("texts", "chats"):
        if inputs[kind].keys() & extra[kind].keys():
            raise ValueError("duplicate test input")
        inputs[kind].update(extra[kind])
        for name, sample in extra[kind].items():
            if kind == "texts":
                ids = tok.encode(sample, add_special_tokens=False)
                if not 97 <= len(ids) <= 256:
                    raise ValueError((name, len(ids)))
            else:
                ids = tok.apply_chat_template([{"role": "user", "content": sample[0]}],
                                              add_generation_prompt=True)
            lines.append(f"{kind[:-1]} {name} " + " ".join(map(str, ids)))
    (folder / "samples.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")


def replay(items, trace, history=None):
    """Reproduce every proposed mask, including candidates rejected by joint KL."""
    scores = {}
    for row in trace:
        bits = row["mask"]
        plan = frozenset(i for i, bit in enumerate(bits) if bit == "1")
        kl = quality.finite(row["kl"])
        if (mask(plan) != bits or plan in scores or kl < 0
                or packed(items, plan) != int(row["packed_bytes"])):
            raise ValueError("invalid joint trace")
        scores[plan] = kl

    visited = set()

    def score(plan):
        if plan not in scores:
            raise ValueError("missing calibration candidate")
        visited.add(plan)
        return scores[plan]

    if score(frozenset(items)) > 1e-10:
        raise ValueError("incorrect W8A8 reference")
    current = frozenset([HEAD])
    for label, units in BUDGETS.items():
        cap = BASE + items[HEAD][0] + units * UNIT
        static, current = search(items, cap, current, score, history=history)
        yield "static_" + label, static, cap, score(static)
        yield "joint_" + label, current, cap, score(current)
    if visited != scores.keys():
        raise ValueError("unexpected calibration candidates")


def check(folder, history=None):
    items = prior()
    rows = quality.read(folder / "plans.csv")
    expected = list(replay(items, quality.read(folder / "trace.csv"), history))
    names = [r[0] for r in expected]
    table = quality.index(rows, ("mode",), [(n,) for n in names])
    for name, chosen, cap, kl in expected:
        row = table[name,]
        header, *lines = (folder / (name + ".plan")).read_text().splitlines()
        plan = {HEAD}
        for line in lines:
            layer, kind = map(int, line.split())
            if not (0 <= layer < HEAD//7 and 0 <= kind < 7):
                raise ValueError("bad projection")
            plan.add(7*layer + kind)
        if (header != f"64 {HEAD//7} {cap} 1" or len(plan) != len(lines)+1 or int(row["cap"]) != cap
                or not packed(items, plan) == int(row["packed_bytes"]) <= cap
                or plan != chosen or len(lines) != int(row["restored"])
                or kl != quality.finite(row["kl"])):
            raise ValueError("plan disagrees with calibration")
    return {name: folder / (name + ".plan") for name in names}


def held_out(folder, order):
    extra = json.loads((folder / "extra.json").read_text(encoding="utf-8"))
    questions = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))["chats"]
    answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    losses = quality.read(folder / "loss.csv")
    logits = quality.read(folder / "logits.csv")
    rows = []
    for name in order:
        fresh = [r for r in losses if r["variant"] == name and r["text"] in extra["texts"]]
        matches = [r for r in logits if r["variant"] == name and r["text"] in extra["texts"]]
        hits = [k for k, (_, answer) in questions.items() if answer and
                re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", answers[name][k], re.I)]
        rows.append(dict(mode=name, fresh_targets=len(fresh), fresh_ppl=quality.ppl(fresh),
                         fresh_top1=sum(r["w8_top1"] == r["w4_top1"] for r in matches)
                         if name != quality.BASE else len(extra["texts"])*65,
                         contains_answer=len(hits), prompts=" ".join(hits)))
    write(folder / "held_out.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--exe", type=Path)
    args = parser.parse_args()
    folder = args.folder
    history = []
    plans = check(folder, history)
    write(folder / "iterations.csv", history)
    order = ("w8a8", "g64_head", *plans)
    if args.exe:
        prepare(args.model, folder)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            quality.measure(args.exe, args.model, Path(tmp), order, plans, folder)
            quality.combine(Path(tmp), folder, order)
    sizes = {r["mode"]: r["packed_bytes"] for r in quality.read(folder / "plans.csv")}
    for row in quality.read(folder / "memory.csv"):
        if row["mode"] in sizes and sizes[row["mode"]] != row["packed_bytes"]:
            raise ValueError("runtime packed size differs from calibration")
    quality.summarize(args.model, folder, order, folder)
    held_out(folder, order)


if __name__ == "__main__":
    main()
