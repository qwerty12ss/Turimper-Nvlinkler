"""Recompute the H10 report from the exported benchmark counters. Python 3.9+."""
from pathlib import Path
import csv
from math import isclose
from statistics import median

base = Path(__file__).parent / 'results'


def read(name):
    with (base / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check(x, y, label):
    require(isclose(float(x), float(y), rel_tol=2e-7, abs_tol=2e-7), (label, x, y))


def key(row):
    return row['tag'], row['k'], row['task']


cold, meds, totals, audits = map(read, ['cold', 'medians', 'overall', 'audit'])
by_task = {key(r): r for r in meds}
require(len(cold) == 60 and len(meds) == len(by_task) == 24, 'incomplete benchmarks')
for row in cold:
    tag, k, task = key(row)
    require(key(row) in by_task, key(row))
    get = lambda name: float(row[name])
    check(get('prompt'), int(k) * 1024, 'prompt')
    check(get('image'), 1024, 'image')
    check(get('prefill_tps'), get('prompt') / get('prefill_s'), 'prefill')
    check(get('decode_tps'), (get('generated') - 1) / get('decode_s'), 'decode')
    check(get('offered'), 7 * get('windows'), 'K7')
    check(get('window_ms'), 1000 * get('decode_s') / get('windows'), 'window')
    check(get('accept_pct'), 100 * get('accepted') / get('offered'), 'acceptance')
    if tag != 'H-strict':
        expect = 'S' if int(k) >= (256 if tag == 'H10' else 512) else 'B'
        require(row['graph'] == expect, (key(row), 'graph'))
        require(row['tokens_vs_H9'] == row['text_vs_H9'] == 'True', (key(row), 'response'))
for key0, row in by_task.items():
    samples = [r for r in cold if key(r) == key0]
    count = 1 if key0[0] == 'H-strict' else 3
    require(sorted(int(r['rep']) for r in samples) == list(range(1, count + 1)), key0)
    for col in ('prefill_s', 'decode_s', 'windows', 'accepted', 'offered', 'elapsed_s',
                'generated', 'prompt', 'prefill_tps', 'decode_tps', 'accept_pct', 'window_ms'):
        check(row[col], median(float(r[col]) for r in samples), (key0, col))
for total in totals:
    group, tag = total['group'], total['tag']
    rows = [r for r in meds if r['tag'] == tag
            and (group == r['k'] or group in ('all', 'heldout8')
                 or (group in ('six', 'heldout5') and r['k'] != '128'))
            and not (group.startswith('heldout') and (r['k'], r['task']) == ('256', 'print'))]
    n = len(rows)
    require(n == int(total['n']), group)
    add = lambda name: sum(float(r[name]) for r in rows)
    check(total['pp'], add('prompt') / add('prefill_s'), group)
    check(total['decode'], (add('generated') - n) / add('decode_s'), group)
    check(total['acc'], 100 * add('accepted') / add('offered'), group)
    check(total['window'], 1000 * add('decode_s') / add('windows'), group)
    check(total['elapsed'], add('elapsed_s'), group)
audited = {key(r) for r in audits}
require(len(audited) == len(audits) == 18, 'incomplete audits')
for r in audits:
    require(r['tag'] in ('H9', 'H10') and r['same_ids'] == r['cold_repeat'] == r['audit_cold'] == 'True', key(r))
    check(r['positions'], float(by_task[key(r)]['generated']) - 1, 'positions')
    check(r['logits'], int(r['positions']) * 248320, 'full vocabulary')
    for col in ('top1_errors', 'bitdiff', 'mean_kl', 'max_kl', 'unresolved'):
        check(r[col], 0, col)
print('Verified exported counters, 24 per-task rows, aggregate rates and audit summaries.')
print('Raw model tensors, prompts and generated content are excluded.')
