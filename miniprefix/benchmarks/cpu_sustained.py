"""Open-loop W8A8 serving. Reuse the same arrivals and output oracle across cache modes."""
import argparse
from contextlib import ExitStack
import gzip
import json
import math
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


def counters(engine):
    return dict(**engine.stats(), **engine.cost_stats(),
                **{'decode_'+k: v for k, v in engine.decode_batch_stats().items()})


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
    if delta['decode_fallbacks']:
        raise RuntimeError('batch fallback')


def run(args):
    prompts = list(oracle(args.worker, args.model))
    header = dict(config=CONFIG, prefix_capacity=48, rates=args.rates, requests=args.requests,
                  repeats=args.repeats, seed=args.seed, mask=args.mask, prompts=prompts, profile=False,
                  model_sha256=sha256(args.model), worker_sha256=sha256(args.worker))
    with ExitStack() as stack:
        stream = stack.enter_context(gzip.open(args.output, 'wt', encoding='utf-8'))
        print(json.dumps(header), file=stream)
        engines = {}
        for enabled in (False, True):
            e = stack.enter_context(NativeEngine(args.worker, args.model, 'cpu-w8a8-paged',
                                    prefix_cache_blocks=48 if enabled else 0, **CONFIG))
            pin(e.process, args.mask)
            engines[enabled] = e
            measure(e, [dict(r, request_id=f'w{i}', arrival_ms=0) for i, r in enumerate(prompts*2)])
            e.clear_prefix_cache()
        for rep in range(args.repeats):
            cells = [(rate, mode) for rate in args.rates for mode in MODES]
            random.Random(args.seed+rep).shuffle(cells)
            for cell, (rate, mode) in enumerate(cells):
                e = engines[mode != 'off']
                key = f'{rep}-{cell}-'
                requests = arrivals(prompts, args.requests, rate, args.seed+rep)
                for r in requests:
                    r['request_id'] = key + r['request_id']
                if mode == 'hot':
                    measure(e, [dict(r, request_id=key+f'p{i}', arrival_ms=0)
                                for i, r in enumerate(prompts)])
                before = counters(e)
                sample = measure(e, requests)
                after = counters(e)
                delta = {k: after[k]-v for k, v in before.items()}
                verify(mode, requests, delta)
                e.clear_prefix_cache()
                if after['live_sequences'] or e.stats()['kv_live_blocks']:
                    raise RuntimeError('live resources after drain and cache clear')
                record = dict(repeat=rep, rate=rate, mode=mode, counters=delta,
                              metrics=metrics(sample, CONFIG['batch_size']), requests=sample['requests'],
                              steps=[[s['start_ms'], s['end_ms']] for s in sample['steps']])
                print(json.dumps(record, separators=(',', ':')), file=stream, flush=True)
                print(rep, rate, mode, round(record['metrics']['interior_tok_s'], 1), flush=True)


def saturation(cells, mode):
    # Use the most heavily offered backlogged points, not peak instantaneous speed.
    loaded = sorted((c for c in cells if c['mode'] == mode and c['backlogged_fraction'] >= .9),
                    key=lambda c: c['rate'])
    if not loaded:
        return None
    return dict(rates=[c['rate'] for c in loaded[-2:]],
                tok_s=statistics.median(c['interior_tok_s'] for c in loaded[-2:]))


def report(path):
    cells = summarize(path)
    summary = dict(cells=cells, saturation={m: saturation(cells,m) for m in MODES})
    path.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('worker','model','output'):
        p.add_argument(name, type=Path)
    p.add_argument('--requests', type=int, default=64)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--rates', type=float, nargs='+', default=[6,24,64,128])
    p.add_argument('--mask', type=lambda s: int(s,0), default=0x55)
    p.add_argument('--seed', type=int, default=1166)
    args = p.parse_args()
    if (args.requests < 16 or args.repeats < 1 or len(set(args.rates)) != len(args.rates)
            or any(not math.isfinite(r) or r <= 0 for r in args.rates)):
        p.error('require at least 16 requests, positive repeats and distinct positive rates')
    run(args)
    report(args.output)
