"""Alternate two resident workers. Affinity applies to timed bursts after model load."""
import argparse
import csv
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from miniprefix.benchmarks.dense_serving import NativeEngine, ROOT, KV, N, OUTPUT, SLOTS


def pin(process, mask):
    if mask <= 0:
        raise ValueError("positive affinity mask required")
    if os.name == "nt":
        import ctypes
        if not ctypes.windll.kernel32.SetProcessAffinityMask(
                ctypes.c_void_p(int(process._handle)), ctypes.c_size_t(mask)):
            raise ctypes.WinError()
    else:
        # Linux sets affinity per thread, including already-created pool threads.
        cores = {i for i in range(mask.bit_length()) if mask >> i & 1}
        for thread in Path(f"/proc/{process.pid}/task").iterdir():
            os.sched_setaffinity(int(thread.name), cores)


def burst(engine, prompts, trial, slots):
    rows = {f"{trial}-{i}": [] for i in range(N)}
    start = perf_counter_ns()
    for key, prompt in zip(rows, prompts):
        engine.submit(key, prompt, OUTPUT, None)
    decode_ns = decoded = 0
    for _ in range(N*(OUTPUT+2)):
        before = perf_counter_ns()
        events = engine.step()
        end = perf_counter_ns()
        step = engine.last_step_stats()
        if not step["prefill_tokens"] and step["decode_tokens"]:
            decode_ns += end-before
            decoded += step["decode_tokens"]
        for event in events:
            row = rows[event["request_id"]]
            row.append((event["token_id"], event["received_ns"]))
            if event["token_id"] is None or event["finish_reason"] != ("length" if len(row)==OUTPUT else None):
                raise RuntimeError(event)
        if not engine.pending:
            break
    stats = engine.stats()
    if (engine.pending or any(len(r)!=OUTPUT for r in rows.values()) or not decoded
            or stats["peak_kv_bytes"] != slots*KV or any(stats[k] for k in
                ("live_sequences", "live_kv_bytes", "kv_reserved_bytes"))):
        raise RuntimeError("invalid burst")
    return [[v for v,_ in r] for r in rows.values()], dict(
        elapsed_ns=end-start, decode_ns=decode_ns, decoded=decoded,
        ttft_sum_ns=sum(r[0][1]-start for r in rows.values()),
        itl_sum_ns=sum(r[-1][1]-r[0][1] for r in rows.values()))


def run(args):
    prompts = [list(map(int,line.split()[2:34])) for line in
               (ROOT/"docs/benchmarks/int4-objective/samples.txt").read_text().splitlines()
               if line.startswith("text ")][:N]
    expected = None
    for slots in SLOTS:
        with ExitStack() as stack:
            workers = {}
            for name, path in (("old", args.reference), ("new", args.worker)):
                engine = stack.enter_context(NativeEngine(path, args.model, "cpu-w8a8", context=96,
                    batch_size=4, token_budget=32, chunk_size=16, dense_kv_bytes=slots*KV))
                pin(engine.process, args.mask)
                workers[name] = engine
            for trial in range(-1, 6):
                for name in (reversed(workers) if trial%2 else workers):
                    ids, metrics = burst(workers[name], prompts, trial, slots)
                    if expected is None:
                        expected = ids
                    if expected != ids:
                        raise RuntimeError("token mismatch")
                    if trial >= 0:
                        yield dict(mask=hex(args.mask), slots=slots, trial=trial, worker=name, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "worker", "model", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--mask", required=True, type=lambda s: int(s,0))
    args = parser.parse_args()
    rows = list(run(args))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
