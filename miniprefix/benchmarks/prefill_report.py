"""Validate paired MiniPrefix Prefill measurements and produce summary CSVs."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from miniprefix.benchmarks.baseline import percentile

KEY = ('batch', 'length', 'pct', 'ragged', 'kv')
PROJECTIONS = ('qkv', 'output', 'up_gate', 'down', 'head')
STAGES = ('embedding', 'norm', 'kv_write', 'rope', 'attention', 'activation',
          'residual') + PROJECTIONS + ('validate', 'cow_ns')
SUBSETS = ('quantize', 'softmax')


def modes(row):
    if 'operator_team' in row:
        if 'profile_team' in row:
            raise ValueError('ambiguous comparison')
        return ('baseline', 'optimized')
    return ('baseline', 'parallel') if 'profile_team' in row else ('serial', 'batch')


def validate(row):
    n, length, pct, hit, ragged = (int(row[k]) for k in ('batch','length','pct','hit','ragged'))
    actual = sum((length >> (i%4) if ragged else length) - hit for i in range(n))
    if (n < 1 or (ragged and length >> min(3,n-1) <= hit) or ragged not in (0,1) or not 0 <= pct < 100 or hit != length*pct//100
            or actual != int(row['tokens']) or actual < n or row['identical'] != '1'
            or row['mode'] not in modes(row) or row['kv'] not in ('dense','paged')):
        raise ValueError('invalid batch, reuse or logits')
    cow = n if row['kv']=='paged' and hit%16 else 0
    if int(row['cow_pages']) != cow:
        raise ValueError('wrong number of partial-page copies')
    times = list(map(float,row['ttft_ms'].split()))
    if (len(times)!=n or any(not math.isfinite(x) or x<=0 for x in times)
            or times != sorted(times) or times[-1]!=float(row['prefill_ms'])
            or (row['mode']!='serial' and times[0]!=times[-1])):
        raise ValueError('invalid TTFT')
    if any(not math.isfinite(float(row[k])) or float(row[k])<0 for k in
           ('prefill_cpu_ms','decode_cpu_ms','decode_ms') + STAGES + SUBSETS):
        raise ValueError('invalid measurement')
    if int(row['steps'])<=0 or not float(row['decode_ms'])>0:
        raise ValueError('invalid decode')
    if int(row['retained_bytes'])<0 or not (0 < int(row['kv_bytes']) <= int(row['base_bytes'])
            <= int(row['peak_bytes']) - int(row['retained_bytes'])):
        raise ValueError('invalid tensor accounting')
    stage = sum(int(row[k]) for k in STAGES)
    if int(row['softmax'])>int(row['attention']) or int(row['quantize'])>sum(int(row[k]) for k in PROJECTIONS):
        raise ValueError('invalid nested stage')
    if (int(row['trial']) == -1) != (stage > 0) or stage > times[-1]*1e6 + 1:
        raise ValueError('invalid profile separation')
    if 'profile_team' in row or 'operator_team' in row:
        # Both arms in the operator experiment keep parallel Attention.
        team = int(row.get('operator_team',row.get('profile_team')))
        parallel = n > 1 and ('operator_team' in row or row['mode'] == 'parallel')
        valid = 2 <= team <= 8 if parallel else team == 1
        if (stage and not valid) or (not stage and team != 0):
            raise ValueError('unexpected Attention team')
    return times


def summarize(rows, repeats):
    groups = defaultdict(dict)
    arms = None
    for row in rows:
        validate(row)
        if arms is None:
            arms = modes(row)
        elif arms != modes(row):
            raise ValueError('mixed benchmark modes')
        key = tuple(row[k] for k in KEY)
        index = (row['mode'],int(row['trial']))
        if index in groups[key]:
            raise ValueError('duplicate sample')
        groups[key][index] = row
    if not groups or repeats < 1:
        raise ValueError('empty benchmark')
    expected = {(mode,i) for mode in arms for i in range(-1,repeats)}
    for key, group in groups.items():
        if group.keys() != expected:
            raise ValueError('unpaired measurements')
        if len({r['steps'] for r in group.values()})!=1:
            raise ValueError('different decode lengths')
        if 'operator_team' in group[arms[0],-1]:
            if group[arms[0],-1]['operator_team'] != group[arms[1],-1]['operator_team']:
                raise ValueError('different Attention teams')
        for mode in arms:
            timed = [group[mode,i] for i in range(repeats)]
            prof = group[mode,-1]
            n = int(key[0])
            tokens = int(prof['tokens'])
            per_request = [validate(r) for r in timed]
            ttft = [t for times in per_request for t in times]
            tpot = [float(r['decode_ms'])/int(r['steps']) for r in timed]
            result = dict(zip(KEY,key))
            result.update(mode=mode, requests=len(ttft), repeats=repeats, tokens=tokens,
                          hit=int(prof['hit']), cow_pages=int(prof['cow_pages']))
            if 'profile_team' in prof:
                result['profile_team'] = int(prof['profile_team'])
            result['first_request_ms'] = median(times[0] for times in per_request)
            for label, values in [('ttft',ttft),('tpot',tpot),('burst',[t[-1] for t in per_request])]:
                for p in (50,95,99):
                    result[f'{label}_p{p}_ms'] = percentile(values,p/100)
            for metric in ('prefill_ms','prefill_cpu_ms','decode_cpu_ms','kv_bytes',
                           'base_bytes','peak_bytes','retained_bytes'):
                result[metric] = median(float(r[metric]) for r in timed)
            duration = result['prefill_ms']
            result['new_tok_s'] = tokens*1000/duration
            result['prefill_cpu_ms_per_new_token'] = result['prefill_cpu_ms']/tokens
            result['decode_cpu_ms_per_step'] = result['decode_cpu_ms']/int(prof['steps'])
            result['prompt_tok_s'] = (tokens+n*int(prof['hit']))*1000/duration
            result['end_to_end_tok_s'] = median(n*(1+int(r['steps']))*1000 /
                                                (float(r['prefill_ms'])+float(r['decode_ms'])) for r in timed)
            result['profile_ms'] = float(prof['prefill_ms'])
            for k in STAGES + SUBSETS:
                result[k.removesuffix('_ns')+'_ms'] = int(prof[k])/1e6
            result['projection_ms'] = sum(result[k+'_ms'] for k in PROJECTIONS)
            if 'operator_team' in prof:
                result['attention_threads'] = int(prof['operator_team'])
                result['norm_residual_ms'] = result['norm_ms'] + result['residual_ms']
                result['projection_excl_quantize_ms'] = result['projection_ms'] - result['quantize_ms']
            result['unattributed_ms'] = result['profile_ms'] - sum(int(prof[k]) for k in STAGES)/1e6
            yield result


def report(path, repeats):
    with path.open(newline='') as f:
        data = list(summarize(csv.DictReader(f),repeats))
    with path.with_suffix('.summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('repeats', type=int)
    args = parser.parse_args()
    report(args.csv,args.repeats)
