"""Verify the analysis from CSVs and archives without running kernels or touching the service."""
from pathlib import Path
import math,csv,re,statistics,collections
root=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((root/'data'/f'{n}.csv').open()))
def check():
 for f in root.glob('*.md'):
    for path in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        if path.startswith('https:'):continue
        assert (root/path.split('#')[0]).is_file(),path
 for r in read('summary'):
    for i in [1,2]:
        values=[float(x['us']) for x in read(r['set']+str(i)) if x['op']==r['op']]
        assert len(values)==(51 if r['set']=='cost' else 41)
        assert math.isclose(statistics.median(values),float(r['median_'+str(i)]))
        assert math.isclose(statistics.quantiles(values,n=100,method='inclusive')[94],float(r['p95_'+str(i)]))
 trace=read('trace_end')
 assert all(r['extra_windows']=='1' for r in trace)
 for group,total,bad in [('short',185,11),('long',59744,20)]:
    rows=[r for r in trace if r['name']!='ledger' and (r['name']=='fox')==(group=='short')]
    assert sum(int(r['labels_seen']) for r in rows)==total
    assert sum(int(r['labels_past_end']) for r in rows)==bad
 a={r['category']:r for r in read('by_action')}
 names=['write_tests','final','read_tests','read_source','run_tests','write_file']
 for f,v in [('n',47),('generated',18414),('SP',4193),('H17',4210),('sp_trimmed',77),('sp_partial',36),('sp_vs_h17',17)]:
    assert sum(int(a[n][f]) for n in names)==int(a['all'][f])==v
 miss=read('first_miss')
 assert sum(int(x['n']) for x in miss)==17321
 assert sum(int(x['n']) for x in miss if x['coverage']=='top16')==9179
 assert sum(int(x['selector_correct']) for x in miss if x['node']!='internal')==2146
 last={r['group']:r for r in read('last_slot')}
 assert sum(int(last[f'depth{i}']['count']) for i in range(1,8))==18737
 assert int(last['all']['possible_raw1'])-int(last['all']['loss'])+int(last['depth7']['loss'])==188
 assert int(last['all']['possible_16'])-int(last['all']['loss'])+int(last['depth7']['loss'])==1698
 cases=[r for r in read('pairs') if r['group']=='all' and r['kind']=='same_token_different_parent'][0]
 assert [int(cases[f]) for f in ('pairs','different','one_on_path','one_on_path_different')]==[4280,1758,1521,513]
 print('Checks passed. Matched links and aggregated metrics for SM75 microbenchmarks, agent actions, archived traces and K7 budget.')
if __name__=='__main__':check()
