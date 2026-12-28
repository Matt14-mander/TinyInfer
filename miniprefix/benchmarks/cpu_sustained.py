"""Open-loop W8A8 serving. Reuse the same arrivals and output oracle across cache modes."""
import argparse
import csv
from contextlib import ExitStack
import gzip
import json
import math
import os
from pathlib import Path
import random
import statistics

from miniprefix.benchmarks.baseline import measure
from miniprefix.benchmarks.dense_recheck import NativeEngine, ROOT, pin
from miniprefix.benchmarks.sustained import arrivals, metrics, summarize
from miniprefix.tools.verify_real_model import sha256

CONFIG = dict(context=96, batch_size=8, token_budget=256, chunk_size=32,
              block_tokens=16, kv_blocks=128)
MODES = ('off', 'cold', 'hot')


def oracle(worker, model):
    lines = (ROOT/'docs/benchmarks/int4-objective/samples.txt').read_text().splitlines()
    prompts = [list(map(int, line.split()[2:34])) for line in lines if line.startswith('text ')][:4]
    if len({tuple(p) for p in prompts if len(p) == 32}) != 4:
        raise ValueError('need four distinct prompts')
    with NativeEngine(worker, model, 'cpu-w8a8', context=96, batch_size=1) as engine:
        for i, prompt in enumerate(prompts):
            engine.submit(str(i), prompt, 8, None)
            events = []
            while engine.pending:
                events.extend(engine.step())
            if len(events) != 8 or events[-1]['finish_reason'] != 'length':
                raise RuntimeError('dense oracle failed')
            yield dict(prompt_tokens=prompt, max_new_tokens=8,
                       expected_tokens=[e['token_id'] for e in events])


def counters(engine, track_prefill=False):
    packed = engine.prefill_batch_stats() if track_prefill else {}
    return dict(**{"packed_"+k: v for k, v in packed.items()}, **engine.stats(), **engine.cost_stats(),
                **{'decode_'+k: v for k, v in engine.decode_batch_stats().items()})


def packed_fraction(requests, counters):
    """Fraction of actually computed Prefill tokens in pure or mixed batches."""
    work = sum(len(r["prompt_tokens"]) for r in requests) - counters["prefix_reused_tokens"]
    packed = counters["packed_prefill_tokens"]
    if work < len(requests) or not 0 <= packed <= work or not requests:
        raise ValueError("invalid packed Prefill accounting")
    return packed / work


def verify(mode, requests, delta):
    if mode not in MODES:
        raise ValueError("invalid cache mode")
    expected = sum(len(r['prompt_tokens'])+r['max_new_tokens']-1 for r in requests)
    reused = delta['prefix_reused_tokens']
    maximum = sum(len(r['prompt_tokens'])-1 for r in requests)
    if not 0 <= reused <= maximum or delta['forward_tokens']+reused != expected:
        raise RuntimeError('invalid prefix accounting')
    if ((mode == 'off' and reused) or (mode == 'hot' and reused != maximum)
            or (mode == 'cold' and not 0 < reused < maximum)):
        raise RuntimeError('cache regime mismatch')
    if delta['decode_fallbacks'] or delta.get('packed_fallbacks', 0):
        raise RuntimeError('batch fallback')


def run(args, reference=None):
    prompts = list(oracle(args.worker, args.model))
    track = getattr(args, 'track_prefill', False)
    header = dict(track_prefill=track, policy=os.getenv("MINIPREFIX_CPU_POLICY", "blocking"), config=CONFIG,
                  prefix_capacity=48, rates=args.rates, requests=args.requests,
                  repeats=args.repeats, seed=args.seed, mask=args.mask, prompts=prompts, profile=False,
                  model_sha256=sha256(args.model))
    with ExitStack() as stack:
        streams = {}
        engines = {}
        for worker, output in [(args.worker, args.output)] + ([reference] if reference else []):
            stream = stack.enter_context(gzip.open(output, 'wt', encoding='utf-8'))
            streams[worker] = stream
            meta = dict(header, worker_sha256=sha256(worker))
            if worker != args.worker:
                meta['policy'] = 'blocking'
            print(json.dumps(meta), file=stream)
            for enabled in (False, True):
                e = stack.enter_context(NativeEngine(worker, args.model, 'cpu-w8a8-paged',
                                        prefix_cache_blocks=48 if enabled else 0, **CONFIG))
                pin(e.process, args.mask)
                engines[worker, enabled] = e
                measure(e, [dict(r, request_id=f'w{i}', arrival_ms=0) for i, r in enumerate(prompts*2)])
                e.clear_prefix_cache()
        for rep in range(args.repeats):
            cells = [(rate, mode) for rate in args.rates for mode in MODES]
            random.Random(args.seed+rep).shuffle(cells)
            for cell, (rate, mode) in enumerate(cells):
                # Alternate order for the same rate and mode across repeats.
                for worker in (reversed(streams) if rep % 2 else streams):
                    e = engines[worker, mode != 'off']
                    key = f'{rep}-{cell}-'
                    requests = arrivals(prompts, args.requests, rate, args.seed+rep)
                    for r in requests:
                        r['request_id'] = key + r['request_id']
                    if mode == 'hot':
                        measure(e, [dict(r, request_id=key+f'p{i}', arrival_ms=0)
                                    for i, r in enumerate(prompts)])
                    before = counters(e, track)
                    sample = measure(e, requests)
                    after = counters(e, track)
                    delta = {k: after[k]-v for k, v in before.items()}
                    verify(mode, requests, delta)
                    e.clear_prefix_cache()
                    if after['live_sequences'] or e.stats()['kv_live_blocks']:
                        raise RuntimeError('live resources after drain and cache clear')
                    record = dict(repeat=rep, rate=rate, mode=mode, counters=delta,
                                  metrics=metrics(sample, CONFIG['batch_size']), requests=sample['requests'],
                                  steps=[[s['start_ms'], s['end_ms']] for s in sample['steps']])
                    if track:
                        record["metrics"]["packed_prefill_fraction"] = packed_fraction(requests, delta)
                        for k, v in delta.items():
                            if k.startswith("packed_"):
                                record["metrics"][k] = v
                    print(json.dumps(record, separators=(',', ':')), file=streams[worker], flush=True)
                    print(worker.name, rep, rate, mode, round(record['metrics']['interior_tok_s'], 1), flush=True)


def saturation(cells, mode):
    # Use the most heavily offered backlogged points, not peak instantaneous speed.
    loaded = sorted((c for c in cells if c['mode'] == mode and c['backlogged_fraction'] >= .9),
                    key=lambda c: c['rate'])
    if not loaded:
        return None
    return dict(rates=[c['rate'] for c in loaded[-2:]],
                tok_s=statistics.median(c['interior_tok_s'] for c in loaded[-2:]))


def validate_pair(left, right):
    with gzip.open(left, 'rt', encoding='utf-8') as a, gzip.open(right, 'rt', encoding='utf-8') as b:
        headers = [json.loads(next(f)) for f in (a, b)]
        for h in headers:
            h.pop('worker_sha256')
            h.pop('policy')
        if headers[0] != headers[1]:
            raise ValueError('different serving workloads')
        h = headers[0]
        expected = {(i, r, mode) for i in range(h['repeats']) for r in h['rates'] for mode in MODES}
        for line in a:
            x, y = json.loads(line), json.loads(next(b, 'null'))
            if not y or any(x[k] != y[k] for k in ('rate', 'mode', 'repeat')):
                raise ValueError('unpaired serving runs')
            expected.remove((x['repeat'], x['rate'], x['mode']))
            def signature(run):
                return [(q['request_id'], q['arrival_ms'], q['tokens']) for q in run['requests']]
            if len(x['requests']) != h['requests'] or signature(x) != signature(y):
                raise ValueError('different arrivals or outputs')
        if expected or next(b, None) is not None:
            raise ValueError('missing or extra runs')


def validate_cache_pair(base, final):
    """Only for fixed prompts that must give the same cache work across revisions."""
    validate_pair(base, final)
    keys = ("prefix_hits", "prefix_misses", "prefix_reused_tokens", "prefix_evictions",
            "kv_cached_blocks", "lookup_calls", "publish_calls", "forward_tokens",
            "cow_pages", "cow_bytes", "packed_fallbacks", "decode_fallbacks")
    with gzip.open(base, "rt") as a, gzip.open(final, "rt") as b:
        next(a)
        next(b)
        for x, y in zip(a, b):
            left, right = json.loads(x)["counters"], json.loads(y)["counters"]
            for key in keys:
                if left[key] != right[key]:
                    raise ValueError(f"cache work differs: {key}")


def serving_table(paths, output):
    """Flatten matched runs, keeping each load and measurement window explicit."""
    rows = []
    for base, final in paths:
        validate_pair(base, final)
        for version, path in (("base", base), ("final", final)):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                header = json.loads(next(stream))
                if not header.get("track_prefill"):
                    raise ValueError("need --track-prefill on both revisions")
                fractions = {}
                # Also supports runs recorded before the derived fraction was added.
                for line in stream:
                    run = json.loads(line)
                    prompts = arrivals(header["prompts"], header["requests"], run["rate"],
                                       header["seed"]+run["repeat"])
                    fractions.setdefault((run["rate"], run["mode"]), []).append(
                        packed_fraction(prompts, run["counters"]))
            for cell in summarize(path):
                row = dict(version=version, requests=header["requests"], repeats=header["repeats"],
                           rate=cell["rate"], mode=cell["mode"])
                for metric in ("ttft_ms", "tpot_ms", "latency_ms"):
                    for q in ("p50", "p95", "p99"):
                        row[metric+"_"+q] = round(cell[metric][q], 3)
                for field in ("reuse_per_request", "packed_prefill_batches", "packed_mixed_batches",
                              "packed_prefill_tokens", "packed_decode_tokens", "packed_fallbacks",
                              "full_tok_s", "interior_tok_s", "backlogged_fraction"):
                    row[field] = round(cell[field], 5)
                coverage = fractions[cell["rate"], cell["mode"]]
                row["packed_prefill_fraction"] = round(statistics.median(coverage), 6)
                row["saturated"] = int(cell["backlogged_fraction"] >= 0.9)
                rows.append(row)
    with output.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(path):
    cells = summarize(path)
    summary = dict(cells=cells, saturation={m: saturation(cells,m) for m in MODES})
    path.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('worker','model','output'):
        p.add_argument(name, type=Path)
    p.add_argument('--reference', type=Path, nargs=2, metavar=('REFERENCE_WORKER', 'OUTPUT'))
    p.add_argument('--track-prefill', action='store_true',
                   help='require PREFILL_STATS on both workers and reject packed fallbacks')
    p.add_argument('--verify-cache', action='store_true',
                   help='also require identical prefix, eviction and COW counters on the paired workload')
    p.add_argument('--requests', type=int, default=64)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--rates', type=float, nargs='+', default=[6,24,64,128])
    p.add_argument('--mask', type=lambda s: int(s,0), default=0x55)
    p.add_argument('--seed', type=int, default=1166)
    args = p.parse_args()
    if (args.requests < 16 or args.repeats < 1 or len(set(args.rates)) != len(args.rates)
            or any(not math.isfinite(r) or r <= 0 for r in args.rates)):
        p.error('require at least 16 requests, positive repeats and distinct positive rates')
    if args.reference and (args.reference[0].resolve()==args.worker.resolve()
                           or args.reference[1].resolve()==args.output.resolve()):
        p.error('reference requires a separate legacy worker and output')
    if args.verify_cache and not (args.reference and args.track_prefill):
        p.error('--verify-cache requires --reference and --track-prefill')
    run(args, args.reference)
    report(args.output)
    if args.reference:
        if args.verify_cache:
            validate_cache_pair(args.reference[1], args.output)
        else:
            validate_pair(args.output, args.reference[1])
        report(args.reference[1])
        if args.track_prefill:
            serving_table([(args.reference[1], args.output)], args.output.with_suffix(".paired.csv"))
