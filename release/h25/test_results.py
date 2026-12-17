"""Recompute H25/H15 from the released counters, without model inputs or a GPU."""
import ast
import csv
import hashlib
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

    def test_docker(self):
        for prefix in ('pre-', ''):
            with self.subTest(prefix=prefix):
                self.check_docker(prefix)

    def check_docker(self, prefix, directory='docker-r2'):
        def read(name):
            with (DATA.parent / directory / f'{prefix}h25-{name}.csv').open(encoding='utf-8', newline='') as f:
                return list(csv.DictReader(f))

        counters = read('counters')
        checks = read('checks')
        pairs = read('pairs')
        ref = {(r['k'], r['task'], r['phase']): r for r in load('six')}
        self.assertEqual(len(checks), 12)
        self.assertEqual(len(counters), 24)
        self.assertEqual({(r['k'], r['task'], r['phase']) for r in checks}, set(ref))
        self.assertEqual({(r['build'], (r['context_k'], r['task'], r['phase'])) for r in counters},
                         {(build, key) for build in ('lab','docker') for key in ref})
        for row in counters:
            original = ref[row['context_k'], row['task'], row['phase']]
            self.assertEqual(row['finish'], 'stop')
            for key in ('prompt','image','generated','reasoning_tokens','cached','windows','proposed','accepted'):
                self.assertEqual(float(row[key]), float(original[key]))
            if row['build'] == 'lab':
                for key in ('prefill_s','decode_s','ttft_s','visible_stream','wall_s'):
                    self.assertEqual(float(row[key]), float(original[key]))
        for row in checks:
            for check in ('exact_ids','exact_text','exact_counts','exact_hashes','exact_cache','clean','same_feedback','first_reasoning'):
                self.assertEqual(row[check], 'True')
            self.assertEqual(int(row['first_len']), 1)
            for check in ('h17','graph_v','mask11','feedback'):
                self.assertEqual(int(row[check]), 2)
            self.assertEqual(int(row['h15_repair']), 2 if row['phase']=='warm' else 0)
        self.assertEqual(len(pairs), len({(r['context_k'],r['task'],r['metric']) for r in pairs}))
        for context, task in {(k,t) for k,t,_ in ref} | {('all','all')}:
            summary = {r['metric']: r for r in pairs if (r['context_k'],r['task']) == (context,task)}
            for build in ('lab','docker'):
                subset = [r for r in counters if r['build']==build and
                          (context=='all' or (r['context_k'],r['task']) == (context,task))]
                cold = [r for r in subset if r['phase']=='cold']
                warm = [r for r in subset if r['phase']=='warm']
                def total(column, group=cold):
                    return sum(float(row[column]) for row in group)
                values = {
                    'prefill_tps':total('prompt') / total('prefill_s'),
                    'decode_tps':(total('generated') - len(cold)) / total('decode_s'),
                    'window_ms':1000 * total('decode_s') / total('windows'),
                    'accept_pct':100 * total('accepted') / total('proposed'),
                    'warm_ttft_ms':1000 * total('ttft_s',warm) / len(warm),
                    'cold_wall_s':total('wall_s'),
                    'warm_wall_s':total('wall_s',warm),
                }
                for name, value in values.items():
                    self.assertTrue(isclose(value,float(summary[name][build])),(context,task,build,name))
            for row in summary.values():
                a,b = float(row['lab']),float(row['docker'])
                self.assertAlmostEqual(b-a, float(row['delta']))
                self.assertAlmostEqual(100*(b/a-1), float(row['relative_pct']))

    def test_r3(self):
        for run in ('cold', 'repeat'):
            with self.subTest(run=run):
                self.check_docker(run + '-', 'docker-r3')
        folder = DATA.parent / 'docker-r3'
        with (folder / 'summary.csv').open(encoding='utf-8', newline='') as f:
            rows = {r['build']:r for r in csv.DictReader(f)}
        self.assertEqual(set(rows), {'lab','r2','cold','repeat'})
        for build, row in rows.items():
            path = (folder / f'{build}-h25-pairs.csv' if build in ('cold','repeat') else
                    DATA.parent / 'docker-r2/h25-pairs.csv')
            with path.open(encoding='utf-8', newline='') as f:
                metrics = {r['metric']:r['lab' if build=='lab' else 'docker'] for r in csv.DictReader(f)
                           if r['context_k']=='all' and r['task']=='all'}
            for key in ('decode_tps','window_ms','prefill_tps','warm_ttft_ms','accept_pct',
                        'cold_wall_s','warm_wall_s'):
                self.assertAlmostEqual(float(metrics[key]),float(row[key]))
            if build in ('cold','repeat'):
                startup = json.loads((folder / f'{build}-startup.json').read_text())
                self.assertGreater(int(row['ready_s']),int(row['raw_health_s']))
                for key in ('raw_health_s','ready_s','graph_capture_s','compile_count','warmup_s'):
                    self.assertAlmostEqual(float(row[key]),startup[key])
                first, second = startup['warmup']
                self.assertEqual(first['prompt'],second['prompt'])
                self.assertEqual(first['cached'],0)
                self.assertGreater(second['cached'],0)
                self.assertAlmostEqual(first['seconds']+second['seconds'],float(row['warmup_s']))
                self.assertEqual({worker['Cpus_allowed_list'] for worker in startup['workers']},
                                 {'18-25','27-34'})
        with (folder / 'cache.csv').open(encoding='utf-8', newline='') as f:
            caches = {row['module']:row for row in csv.DictReader(f)}
        for name in ('triton','flashinfer'):
            self.assertGreater(int(caches[name]['same_sha256_after_suite']),0)

    def test_packaged_hashes(self):
        manifest = {name: h for h, name in (line.split('  ', 1) for line in
                    (HOME / 'snapshot.sha256').read_text().splitlines())}
        self.assertEqual(len(manifest), 285)
        self.assertEqual(sum(name.endswith('.so') for name in manifest), 95)
        for name, value in manifest.items():
            if not name.endswith('.so'):
                self.assertEqual(hashlib.sha256((HOME / name).read_bytes()).hexdigest(), value, name)
        for file, key in [('resident13.py','_STAGE_SHA'), ('.build/site/vllm/keep_runtime.py','RUNTIME_SHA')]:
            tree = ast.parse((HOME / 'snapshot' / file).read_text())
            pins = [ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == key for t in node.targets)]
            self.assertEqual(pins, [manifest['snapshot/.build/libstage.so']])

    def test_release(self):
        mode=json.loads((HOME/'snapshot/mode13').read_text())
        self.assertEqual([mode[key] for key in ('pp20','mask19','variant17','prefill17')],[18171,11,3,3])
        self.assertEqual((HOME/'snapshot/which6').read_text().strip(),'V')
        self.assertFalse(any('h22' in p.lower() for p in (HOME/'snapshot.sha256').read_text().splitlines()))


if __name__ == '__main__':
    unittest.main()
