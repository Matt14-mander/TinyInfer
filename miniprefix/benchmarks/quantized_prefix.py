"""Two-turn W8A8 replay with disabled, cold and hot prefix caches."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from miniprefix.bindings.python.client import NativeEngine

ROOT = Path(__file__).resolve().parents[2]


def generate(engine, key, prompt):
    before = engine.stats()
    cost = engine.cost_stats()
    start = perf_counter_ns()
    engine.submit(key, prompt, 8, None)
    events = list(engine.events())
    if len(events) != 8 or events[-1]["finish_reason"] != "length":
        raise RuntimeError(events)
    times = [e["received_ns"] for e in events]
    after = engine.stats()
    if after["live_sequences"] or after["kv_live_blocks"] != after["kv_cache_only_blocks"]:
        raise RuntimeError("leaked request pages")
    delta = {k: v-cost[k] for k,v in engine.cost_stats().items()}
    return [e["token_id"] for e in events], dict(
        reused=after["prefix_reused_tokens"]-before["prefix_reused_tokens"],
        computed=after["forward_tokens"]-before["forward_tokens"],
        ttft_ms=(times[0]-start)/1e6, tpot_ms=(times[-1]-times[0])/7e6,
        tok_s=8e9/(times[-1]-start), cow_pages=delta["cow_pages"],
        cow_bytes=delta["cow_bytes"], cow_ns=delta["cow_copy_ns"])


def run(worker, model):
    texts = [list(map(int,line.split()[2:])) for line in
             (ROOT/"docs/benchmarks/int4-objective/samples.txt").read_text().splitlines()
             if line.startswith("text ")][:3]
    modes = ["off","cold","hot"]
    with ExitStack() as stack:
        engines = {}
        for enabled in (False,True):
            e = stack.enter_context(NativeEngine(worker,model,"cpu-w8a8-paged",context=96,
                chunk_size=16,block_tokens=16,kv_blocks=32,prefix_cache_blocks=24 if enabled else 0))
            e.set_cost_timing(True)
            generate(e,"warm",texts[0][:16])
            engines[enabled] = e
        for trial, text in enumerate(texts):
            for length in (55,57):  # committed first-turn history 62 or 64
                key = f"{trial}-{length}"
                seed = text[:length]
                generated,_ = generate(engines[False],key,seed)
                prompt = seed + generated + text[length:length+8]
                expected = None
                for mode in modes[trial:]+modes[:trial]:
                    e = engines[mode!="off"]
                    e.clear_prefix_cache()
                    if mode=="hot":
                        actual,_ = generate(e,key+"-seed",seed)
                        if actual != generated:
                            raise RuntimeError("first turn mismatch")
                    ids, metrics = generate(e,key+mode,prompt)
                    if expected is not None and ids != expected:
                        raise RuntimeError("second turn mismatch")
                    expected = ids
                    hit = length+7 if mode=="hot" else 0
                    if metrics["reused"]!=hit or metrics["computed"]!=len(prompt)+7-hit:
                        raise RuntimeError(metrics)
                    if mode=="off" and metrics["cow_pages"]:
                        raise RuntimeError("unexpected private copy")
                    e.clear_prefix_cache()
                    if e.stats()["kv_live_blocks"]:
                        raise RuntimeError("cache clear leaked pages")
                    yield dict(trial=trial,history=length+7,mode=mode,**metrics,
                               tokens=" ".join(map(str,ids)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker")
    parser.add_argument("model")
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    rows = list(run(args.worker,args.model))
    with args.output.open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
