"""Summarize paired B=8 worker runs and independent instrumented Decode steps."""
import argparse
import csv
import json
from pathlib import Path
import statistics as stats

from miniprefix.benchmarks.baseline import percentile

PROJECTIONS = ('qkv', 'output', 'up_gate', 'down', 'head')
OTHER = ('embedding', 'norm', 'residual', 'rope', 'activation', 'validate')


def distribution(values):
    return {k: percentile(values, p) for k, p in
            [('p50', .5), ('p95', .95), ('p99', .99), ('max', 1)]}


def point(row):
    # Quantization is nested inside projections. Worker entry overlaps computation.
    stages = {k: int(row[k])/1e6 for k in PROJECTIONS + OTHER + ('attention',)}
    elapsed = int(row['elapsed_ns'])/1e6
    gap = elapsed - sum(stages.values())
    if gap < -0.01 or bool(int(row['valid_cores'])) != bool(row['mhz']):
        raise ValueError('invalid timing or counter coverage')
    optional = {}
    if 'context_switches' in row:
        for field in ('context_switches', 'limit_pct', 'limit_flags', 'cpu_samples', 'migrations',
                      'budget_us', 'worker_tasks', 'attention_team'):
            optional[field] = float(row[field]) if row[field] else None
        samples = optional['cpu_samples']
        if optional['migrations'] > samples or optional['budget_us'] > int(row['spin_us'])*optional['worker_tasks']:
            raise ValueError('invalid dispatch counters')
        if not samples:
            optional['migrations'] = None
    return dict(**optional, elapsed=elapsed, projection=sum(stages[k] for k in PROJECTIONS),
                other=sum(stages[k] for k in OTHER), gap=gap,
                wake_sum=int(row['wake_sum_ns'])/1e6, wake_max=int(row['wake_max_ns'])/1e6,
                mhz=float(row['mhz']) if row['mhz'] else None, cpu=float(row['cpu_ms']), **stages)


def summarize(rows):
    points = [point(r) for r in rows]
    wall = distribution([p['elapsed'] for p in points])
    result = dict(n=len(rows), elapsed_ms=wall, valid_mhz=sum(p['mhz'] is not None for p in points),
                  wake_max_ms=distribution([p['wake_max'] for p in points]))
    if 'context_switches' in points[0]:
        result['counters'] = {}
        for k in ('context_switches', 'migrations', 'limit_pct', 'limit_flags', 'budget_us'):
            values = [p[k] for p in points if p[k] is not None]
            result['counters'][k] = dict(n=len(values), mean=stats.mean(values) if values else None,
                                         min=min(values, default=None), max=max(values, default=None))
    for label, tail in [('body', False), ('tail', True)]:
        group = [p for p in points if (p['elapsed'] >= wall['p95']) == tail]
        values = {k: [p[k] for p in group if p[k] is not None] for k in points[0]}
        result[label] = dict(n=len(group), **{k: stats.mean(v) if v else None for k, v in values.items()})
    result['pearson_elapsed'] = {}
    for k in ('mhz', 'wake_sum', 'wake_max', 'projection', 'attention', 'other', 'gap'):
        pairs = [(p[k], p['elapsed']) for p in points if p[k] is not None]
        try:
            result['pearson_elapsed'][k] = stats.correlation(*zip(*pairs)) if pairs else None
        except stats.StatisticsError:
            result['pearson_elapsed'][k] = None
    return result


def within_trial(rows):
    # Remove trial-level offsets (e.g. changing power limits) before correlating.
    result = {}
    for key in ('mhz', 'wake_sum', 'wake_max'):
        x, y = [], []
        for group in rows:
            pairs = [(p[key], p['elapsed']) for p in group if p[key] is not None]
            if len(pairs) < 2:
                continue
            a, b = zip(*pairs)
            mx, my = stats.mean(a), stats.mean(b)
            x.extend(v - mx for v in a)
            y.extend(v - my for v in b)
        try:
            result[key] = stats.correlation(x, y)
        except stats.StatisticsError:
            result[key] = None
    return result


def paired(rows):
    groups = {}
    for row in rows:
        key = int(row['trial']), int(row['spin_us'])
        group = groups.setdefault(key, [])
        if int(row['step']) != len(group):
            raise ValueError('out of order or duplicate step')
        group.append(row)
    trials = {t for t, _ in groups}
    caps = (0,8) if any(s==8 for _,s in groups) else (0,40)
    if not trials or set(groups) != {(t,s) for t in range(max(trials)+1) for s in caps} or any(
            len(group) != 40 for group in groups.values()):
        raise ValueError('incomplete paired trace')
    results = {}
    for spin in caps:
        runs = [groups[t, spin] for t in sorted(trials)]
        summary = summarize([r for group in runs for r in group])
        summary['within_trial'] = within_trial([[point(r) for r in group] for group in runs])
        results[spin] = summary
    return results


def replay(rows):
    groups, cpu = {}, {}
    for row in rows:
        if int(row['batch']) != 8 or int(row['prompt']) != 256:
            continue
        steps = [int(ns)/1e6 for ns in row['step_ns'].split()]
        group = groups.setdefault(row['worker'], {})
        if len(steps) != 40 or row['trial'] in group:
            raise ValueError('invalid replay')
        group[row['trial']] = steps
        if 'cpu_ms' in row:
            cpu.setdefault(row['worker'], []).append(float(row['cpu_ms']) / len(steps))
    if len(groups) != 2 or len({frozenset(g) for g in groups.values()}) != 1:
        raise ValueError('incomplete worker pairs')
    if cpu and any(len(cpu.get(k, []))!=len(v) for k,v in groups.items()):
        raise ValueError('partial process times')
    return {name: dict(pooled=distribution(sum(group.values(), [])),
                       median_cpu_ms=stats.median(cpu[name]) if cpu else None,
                       median_tpot_ms=stats.median(stats.mean(v) for v in group.values()),
                       trials={t: distribution(v) for t,v in group.items()})
            for name, group in groups.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('workers', type=Path)
    args = parser.parse_args()
    with args.trace.open() as trace, args.workers.open() as workers:
        print(json.dumps(dict(trace=paired(csv.DictReader(trace)),
                              workers=replay(csv.DictReader(workers))), indent=2, allow_nan=False))
