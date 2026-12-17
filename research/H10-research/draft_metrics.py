"""CPU calculations only. Execute from this directory with python3 draft_metrics.py."""
from pathlib import Path
import csv
import json
import math

out = Path(__file__).resolve().parent
repo = out.parents[1]
h9 = repo / 'qwen4-fp8-sm75-tp2/mixed75/h/h9'
perf = out.parent / 'qwen4-35b-sm75-tp2-20261204/performance'
h8 = perf / 'tp2-H8-design-1215'
h7 = h9 / 'history/h7/results'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (out / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in data:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def estimate(source, task, tokens, generated, seconds, windows, proposals, accepts):
    assert proposals == windows * 7
    ms = seconds * 1000 / windows
    rate = (generated - 1) / seconds
    useful = (generated - 1) / windows
    accept_pct = 100 * accepts / proposals
    r = dict(source=source, task=task, prompt=tokens, generated=generated, windows=windows,
             accepts=accepts, accept_pct=accept_pct, elapsed_s=seconds, ms=ms,
             useful_per_window=useful, terminal_correction=generated-1-windows-accepts,
             tps=rate, gain_tps_per_pp=70/ms,
             pp_to_240_fixed_ms=(.24 * ms - useful) * 100 / 7,
             pct_for_240_fixed_ms=accept_pct + (.24 * ms - useful) * 100 / 7,
             ms_for_240_fixed_accept=useful/.24)
    for us in (10, 50, 100, 250):
        scale = (ms + us / 1000) / ms
        r[f'pp_break_even_plus_{us}us'] = 100/7 * useful * (scale-1)
        r[f'pp_to_gain_2pct_plus_{us}us'] = 100/7 * useful * (1.02*scale-1)
    for pp in (-1, 0, .5, 1, 2, 3):
        r[f'tps_{pp}pp_plus_50us'] = 1000*(useful + 7 * pp / 100)/(ms + .05)
    # Strictly faster than control at +50 us overhead, same number of emitted tokens.
    r['fewer_windows_needed_plus_50us'] = math.floor(windows*.05/(ms+.05)) + 1
    return r


cases = []
for r in rows(h9/'results/all9.csv'):
    if r['tag'] == 'coldbest':
        cases.append(estimate('H9_lab', r['task'], int(r['prompt']), int(r['generated']), float(r['decode_s']),
                              *[int(float(r[key])) for key in ('windows', 'proposed', 'accepted')]))
for name, task in [('cold', 'guide'), ('large', 'caption')]:
    r = json.loads((perf/'tp2-H9-live-1215'/f'{name}.json').read_text())
    m = r['metrics']
    cases.append(estimate('H9_api', task, r['input'], r['output'], m['request_decode_time_seconds_sum'],
                          *[int(m['spec_decode_num_' + k + '_total']) for k in ('drafts','draft_tokens','accepted_tokens')]))
assert len(cases) == 5
write('draft_cases.csv', cases)

names = ['sm75tree::build','sm75tree::verify','sm75tree::compact','renew','reduce1','reduce2','_selector_walk_kernel']
costs = []
for k in (128,256,512):
    kernels = rows(h9/f'results/profile/kernels{k}.csv')
    for name in names:
        pair = [r for r in kernels if r['name']==name and r['phase']=='dec']
        assert sorted(x['gpu'] for x in pair) == ['3','4']
        costs.append(dict(k=k, name=name, calls_per_rank=pair[0]['calls'],
                          mean_rank_avg_us=sum(float(x['avg_us']) for x in pair)/2,
                          slower_rank_p95_us=max(float(x['p95_us']) for x in pair)))
write('draft_costs.csv', costs)

# Historical static-vocabulary replay and H7 L histograms concern corresponding tasks,
# but counts are not linked by token or window. Do not equate OOV with failed edges.
recent = {f"{r['k']}-{r['t']}":r for r in rows(h7/'recent.csv') if r['size']=='24576'}
past = []
hist = [0]*8
for r in rows(h8/'hist.csv'):
    if r['policy'] != 'H7L' or r['tag'] not in recent:
        continue
    h = [int(r[f'accept_{i}']) for i in range(8)]
    n = sum(h)
    assert n==int(r['windows'])
    hist = [a+b for a,b in zip(hist,h)]
    o = recent[r['tag']]
    past.append(dict(tag=r['tag'], windows=n, zero_one_pct=100*(h[0]+h[1])/n,
                     ge4_pct=100*sum(h[4:])/n, accepted_pct=float(r['accept_pct']),
                     n=int(o['n']), static_oov=int(o['OOV']), unique_oov=int(o['unique']),
                     repeat_oov=int(o['repeat']), unique_oov_pct=100*int(o['unique'])/int(o['n'])))
assert len(past)==9 and sum(hist)==12862
write('draft_history.csv', past)
print('H7L hist', hist)
for col in ('n','static_oov','unique_oov','repeat_oov'):
    print(col,sum(int(x[col]) for x in past))
for r in rows(h7/'replay.csv'):
    assert int(r['n'])==sum(int(r[k]) for k in ('top16_missing','available','full'))
print('H6 replay', {k:sum(int(r[k]) for r in rows(h7/'replay.csv')) for k in ('n','top16_missing','available','full')})
for c in cases:
    print(c['source'],c['task'],*[round(v,3) for v in list(c.values())[7:20]])
