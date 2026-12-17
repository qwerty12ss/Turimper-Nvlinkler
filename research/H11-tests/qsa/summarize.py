"""Combine independent rounds by taking the slower of two GPUs on each trial."""
from pathlib import Path
import json,csv,statistics,argparse
p=argparse.ArgumentParser()
p.add_argument('folder',type=Path,nargs='?',default=Path(__file__).parent/'results')
args=p.parse_args()
out=[]
for idx in (8,9,11):
    files=[args.folder/f't{idx}-r{rank}.json' for rank in [0,1]]
    if not all(x.is_file() for x in files):continue
    a,b=map(lambda f:json.loads(f.read_text()),files)
    assert a['libsha']==b['libsha'] and a['rank']==0 and b['rank']==1
    print('TEST',idx,'checks',a['checks'],b['checks'])
    for left,right in zip(a['cases'],b['cases'],strict=True):
        assert left['case']==right['case']
        compare=[('h10_score','h11_score'),('h10_select','h11_select')] if idx==8 else (
            [('h10_join','h11_join'),('h10_select','h11_select')] if idx==9 else [('h10_exact','h11_compact'),('h10_p6','h11_compact')])
        def slow(key):
            return [max(x,y) for x,y in zip(left['timings'][key]['runs_us'],right['timings'][key]['runs_us'],strict=True)]
        for base,new in compare:
            x,y=slow(base),slow(new)
            old_us,new_us=statistics.median(x),statistics.median(y)
            differences=[orig-test for orig,test in zip(x,y,strict=True)]
            lower,upper=statistics.quantiles(differences,n=4,method='inclusive')[::2]
            row=dict(test=idx,case=left['case'],base=base,new=new,unit='10_layers' if idx<11 else 'portion_per_rank',
                     rounds=len(x),median_base_us=round(old_us,3),median_new_us=round(new_us,3),
                     paired_saved_us=round(statistics.median(differences),3),wins=sum(v>0 for v in differences),
                     paired_q25_saved_us=round(lower,3),paired_q75_saved_us=round(upper,3),
                     pct_time_saved=round(100*(1-new_us/old_us),3))
            if idx==11:
                for f in ('under','over','bad','replayed_H10_P6','replayed_H11'):
                    row[f]=sum(r['diagnostics'][f] for r in [left,right])
            out.append(row)
            print(idx,row['case'],base,row['median_base_us'],'->',row['median_new_us'],
                  'us, saved',row['pct_time_saved'],'%, paired',row['paired_saved_us'],'us,',row['wins'],'/',len(x))
if out:
    with (args.folder/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)))
        writer.writeheader()
        writer.writerows(out)
