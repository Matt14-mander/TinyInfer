"""P10.7.4 five-way SmolLM2 CPU acceptance. Omit --bench to replay."""
import argparse
import csv
import itertools
import json
import math
import statistics as st
import subprocess
from pathlib import Path

import int4_quality as q
from int4_deploy import SOURCE, write
from int4_warmup import percentile

MODES = ("fp32", "w8a32", "w8a8", "w4a8", "mixed")


def measure(folder, model, bench):
    folder.mkdir(parents=True, exist_ok=True)
    args = [bench, model/"model.mpf", SOURCE/"samples.txt"]
    plan = SOURCE/"mix_mid.plan"
    subprocess.run([*args, "accept", plan, folder], check=True)
    with (folder/"memory.csv").open("w", encoding="ascii", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("load_ms,first_ms,"+q.MEMORY).split(","))
        for mode in MODES:
            print("Scoring", mode, flush=True)
            dest = folder/mode
            dest.mkdir(exist_ok=True)
            row = subprocess.check_output([*args, "score", plan, mode, dest], text=True)
            writer.writerow(row.strip().split(","))
            out.flush()


def timings(folder, texts):
    keys = list(itertools.product(MODES, texts, map(str, range(65))))
    times, errors = [q.index(q.read(folder/file), ("mode", "text", "step"), keys)
                     for file in ("time.csv", "errors.csv")]
    for (mode, text, step), row in times.items():
        slot = (MODES.index(mode)-list(texts).index(text)) % len(MODES)
        if int(row["slot"]) != slot or q.finite(row["ms"]) <= 0:
            raise ValueError("wrong slot or nonpositive latency")
        err = errors[mode, text, step]
        ref = errors["fp32", text, step]
        mae, rmse, peak, cos = (q.finite(err[k]) for k in ("mae", "rmse", "max_abs", "cosine"))
        if (int(err["vocab"]) != 49152 or not 0 <= int(err["top1"]) < 49152
                or err["fp_top1"] != ref["top1"] or not 0 <= mae <= rmse <= peak
                or abs(cos) > 1.000001 or (mode == "fp32" and (peak or cos != 1))):
            raise ValueError("invalid FP32 comparison")
    return times, errors


def summarize(folder, tokenizer, eos):
    texts = q.frozen_texts(SOURCE)
    prompts = json.loads((SOURCE/"inputs.json").read_text(encoding="utf-8"))["chats"]
    memory = q.index(q.read(folder/"memory.csv"), ("mode",), [(m,) for m in MODES])
    times, errors = timings(folder, texts)
    rows, answers, reference = [], {}, {}
    for mode in MODES:
        mem = memory[mode,]
        if (not 0 < int(mem["packed_bytes"]) < int(mem["model_bytes"])
                or min(q.finite(mem[k]) for k in ("load_ms", "first_ms")) <= 0
                or (int(mem["workspace_bytes"]) > 0) != (mode not in ("fp32", "w8a32"))):
            raise ValueError("inconsistent weight or workspace measurement")
        samples = {k: q.read(folder/mode/(k+".csv")) for k in ("loss", "chat")}
        if any(not 0 <= int(r[k]) < 49152 for kind, k in (("chat", "token"), ("loss", "top1"))
               for r in samples[kind]):
            raise ValueError("out-of-range token")
        metrics, answers[mode], losses = q.quality(samples, reference, tokenizer, prompts, eos, texts)
        generated = {k: [] for k in prompts}
        for r in samples["chat"]:
            if int(r["token"]) != eos:
                generated[r["prompt"]].append(int(r["token"]))
        grams = [[tuple(ids[i:i+4]) for i in range(len(ids)-3)] for ids in generated.values()]
        total = sum(map(len, grams))
        repeated = sum(len(g)-len(set(g)) for g in grams)
        same = sum(text == answers["fp32"][key] for key, text in answers[mode].items())
        prefill = [float(times[mode,t,"0"]["ms"]) for t in texts]
        decode = [float(times[mode,t,str(i)]["ms"]) for t in texts for i in range(1,65)]
        err = [v for k,v in errors.items() if k[0] == mode]
        rows.append(dict(**mem, prefill_ms=st.median(prefill), prefill_tok_s=32000/st.mean(prefill),
                         tpot_ms=st.mean(decode), decode_tok_s=1000/st.mean(decode),
                         p95_ms=percentile(decode,.95), p99_ms=percentile(decode,.99),
                         mae=st.mean(float(r["mae"]) for r in err),
                         rmse=math.sqrt(st.mean(float(r["rmse"])**2 for r in err)),
                         max_abs=max(float(r["max_abs"]) for r in err),
                         cosine=st.mean(float(r["cosine"]) for r in err),
                         targets=len(losses), eos_count=sum(int(r["token"]) == eos for r in samples["chat"]),
                         fp32_answers=same, repetition_4gram=repeated/total if total else 0,
                         **metrics))
    sizes = [int(r["packed_bytes"]) for r in rows]
    if not sizes[3] < sizes[4] < sizes[2] == sizes[1] < sizes[0]:
        raise ValueError("unexpected packed weight sizes")
    write(folder/"summary.csv", rows)
    (folder/"answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local SmolLM2 directory containing model.mpf and tokenizer")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bench", type=Path, help="tinyinfer_int4_bench executable")
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.model/"tokenizer.json"))
    eos = json.loads((args.model/"config.json").read_text(encoding="utf-8"))["eos_token_id"]
    if args.bench:
        measure(args.folder, args.model, args.bench)
    summarize(args.folder, tok, eos)
