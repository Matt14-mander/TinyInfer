"""Paired W8A8 workers with separate TTFT and pure Decode step timings."""
import argparse
import csv
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from miniprefix.benchmarks.dense_recheck import NativeEngine, ROOT, pin


def process_ms(process):
    if os.name == "nt":
        import ctypes as ct
        times = [ct.c_uint64() for _ in range(4)]
        if not ct.windll.kernel32.GetProcessTimes(ct.c_void_p(int(process._handle)),
                                                  *(ct.byref(t) for t in times)):
            raise ct.WinError()
        return (times[2].value + times[3].value) / 10000
    fields = Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11])+int(fields[12])) * 1000 / os.sysconf("SC_CLK_TCK")


def burst(engine, prompts, trial, steps):
    size = len(prompts)
    before = engine.decode_batch_stats()
    ids = [f"{size}-{trial}-{i}" for i in range(size)]
    begin = perf_counter_ns()
    for name, prompt in zip(ids, prompts):
        engine.submit(name, prompt, steps + 1, None)
    durations = []
    ttft = []
    tokens = []
    for step in range(steps + 1):
        if step == 1:
            start_cpu = process_ms(engine.process)
        start = perf_counter_ns()
        events = engine.step()
        duration = perf_counter_ns() - start
        stats = engine.last_step_stats()
        if step:
            durations.append(duration)
        else:
            ttft = [event["received_ns"] - begin for event in events]
        if (stats["decode_tokens"] != (size if step else 0)
                or stats["prefill_tokens"] != (0 if step else len(prompts[0]) * size)
                or [e["request_id"] for e in events] != ids
                or any(e["token_id"] is None or e["finish_reason"] !=
                       ("length" if step == steps else None) for e in events)):
            raise RuntimeError((step, stats, events))
        tokens.extend(e["token_id"] for e in events)
    cpu_ms = process_ms(engine.process) - start_cpu
    after = engine.decode_batch_stats()
    batches = steps if size > 1 else 0
    if (engine.pending or after["fallbacks"] != before["fallbacks"]
            or after["batches"] - before["batches"] != batches
            or after["rows"] - before["rows"] != batches * size
            or engine.stats()["kv_live_blocks"]):
        raise RuntimeError((before, after))
    return tokens, durations, ttft, cpu_ms


def run(args):
    texts = [list(map(int, line.split()[2:])) for line in
             (ROOT / "docs/benchmarks/int4-objective/samples.txt").read_text().splitlines()
             if line.startswith("text ")]
    # Continue into the next sample for longer prompts, preserving the
    # original starts for the 16-token baseline.
    corpus = [token for text in texts for token in text]
    if not texts or args.prompt > len(corpus):
        raise ValueError("prompt exceeds available sample tokens")
    starts = []
    offset = 0
    for text in texts:
        starts.append(offset)
        offset += len(text)
    repeated = corpus + corpus
    texts = [repeated[i:i+args.prompt] for i in starts]
    limit = max(96, args.prompt + max(args.steps, 2) + 1)
    with ExitStack() as stack:
        workers = {}
        for name, path in ((args.reference_name, args.reference), (args.worker_name, args.worker)):
            engine = stack.enter_context(NativeEngine(path, args.model, "cpu-w8a8-paged",
                                                       context=limit, batch_size=16,
                                                       token_budget=16*args.prompt, chunk_size=args.prompt,
                                                       kv_blocks=max(128, 16*((limit+15)//16))))
            pin(engine.process, args.mask)
            workers[name] = engine
        sizes = args.sizes
        for trial in range(-1, args.trials):
            offset = trial % len(sizes)
            for size in sizes[offset:] + sizes[:offset]:
                prompts = [texts[i % len(texts)] for i in range(size)]
                expected = None
                steps = args.steps if trial >= 0 else 2
                for name in (reversed(workers) if trial % 2 else workers):
                    tokens, durations, ttft, cpu_ms = burst(workers[name], prompts, trial, steps)
                    ns = sum(durations)
                    if expected is not None and tokens != expected:
                        raise RuntimeError("different generated tokens")
                    expected = tokens
                    if trial >= 0:
                        # Logical weight demand and ideal single sweep, not IMC counters.
                        yield dict(mask=hex(args.mask), trial=trial, batch=size, worker=name,
                                   steps=steps, decode_ns=ns, cpu_ms=cpu_ms, tokens_s=size*steps*1e9/ns,
                                   tpot_ms=ns/steps/1e6, weight_bytes=args.weight_bytes,
                                   effective_GB_s=args.weight_bytes*size*steps/ns,
                                   sweep_GB_s=args.weight_bytes*steps/ns, prompt=args.prompt,
                                   ttft_ns=" ".join(map(str, ttft)),
                                   step_ns=" ".join(map(str, durations)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "worker", "model", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--reference-name", default="serial")
    parser.add_argument("--worker-name", default="gemm")
    parser.add_argument("--mask", type=lambda s: int(s, 0), default=0x55)
    parser.add_argument("--weight-bytes", type=int, required=True)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--prompt", type=int, default=16)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if (args.prompt <= 0 or len(set(args.sizes)) != len(args.sizes)
            or any(n < 1 or n > 16 for n in args.sizes)):
        parser.error("positive prompt and distinct batch sizes in 1..16 required")
    if args.reference_name == args.worker_name:
        parser.error("worker labels must be distinct")
    if args.weight_bytes <= 0 or args.trials < 1 or not 1 <= args.steps <= 79:
        parser.error("positive bytes and trials, 1..79 decode steps required")
    rows = list(run(args))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
