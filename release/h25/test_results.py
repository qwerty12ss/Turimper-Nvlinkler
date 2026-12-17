"""Recompute H25/H15 from the released counters, without model inputs or a GPU."""
import csv
import json
from math import isclose
from pathlib import Path
import unittest

HOME = Path(__file__).resolve().parent
DATA = HOME.parents[1] / 'mixed75/h/h25/data'


def load(name):
    with (DATA / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


class Measurements(unittest.TestCase):
    def test_six(self):
        rows = load('six')
        self.assertEqual(len(rows),12)
        for r in rows:
            self.assertEqual((r['exact_text'], r['exact_ids'],r['finish']), ('True','True','stop'))
            self.assertEqual((r['mask19'],r['pp20'],r['graph']),('11','18171','V'))
            self.assertEqual(int(r['prompt']),int(r['k'])*1024)
            self.assertEqual(int(r['image']),1024)
            self.assertGreater(int(r['reasoning_tokens']),0)
            self.assertLess(float(r['ttft_s']),float(r['visible_stream']))
            self.assertEqual(int(r['cached']),0 if r['phase']=='cold' else
                             {'256':260352,'512':523008}[r['k']])
        for phase in ('warm','cold'):
            group = [r for r in rows if r['phase']==phase]
            self.assertEqual({(r['k'],r['task']) for r in group},
                {(k,t) for k in ('256','512') for t in ('guide','print','scene')})
            self.assertEqual(sum(int(r['generated']) for r in group),47229)
        q = load('quality')
        self.assertEqual([sum(int(r[n]) for r in q) for n in ('raw','review','possible')],[91,95,96])

    def test_weighted(self):
        data = load('measurements')
        for build in ('H15','H25'):
            for k in ('six','256','512'):
                subset=[r for r in data if r['build']==build and (k=='six' or r['k']==k)]
                cold=[r for r in subset if r['phase']=='cold']
                warm=[r for r in subset if r['phase']=='warm']
                self.assertEqual(len(cold),6 if k=='six' else 3)
                self.assertEqual(len(cold),len(warm))
                def total(column):
                    return sum(float(r[column]) for r in cold)
                values = {
                    'prefill_tps':total('prompt') / total('prefill_s'),
                    'decode_tps':(total('generated')-len(cold)) / total('decode_s'),
                    'window_ms':1000 * total('decode_s') / total('windows'),
                    'accept_pct':100 * total('accepted') / total('proposed'),
                    'ttft_warm_avg_ms':1000 * sum(float(r['ttft_s']) for r in warm)/len(warm),
                }
                ref, = (r for r in load('versions') if (r['set'],r['build'])==(k,build))
                for col,v in values.items():
                    self.assertTrue(isclose(v,float(ref[col]),rel_tol=1e-8),(k,build,col,v,ref[col]))

    def test_release(self):
        mode=json.loads((HOME/'snapshot/mode13').read_text())
        self.assertEqual([mode[key] for key in ('pp20','mask19','variant17','prefill17')],[18171,11,3,3])
        self.assertEqual((HOME/'snapshot/which6').read_text().strip(),'V')
        self.assertFalse(any('h22' in p.lower() for p in (HOME/'snapshot.sha256').read_text().splitlines()))


if __name__ == '__main__':
    unittest.main()
