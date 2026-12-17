from pathlib import Path
import csv,os,statistics
root=Path(os.environ['U'])/'data'
out=[]
for k in (128,256,512):
    rows=list(csv.DictReader((root/f't{k}.csv').open()))
    assert len(rows)==10
    for phase in ('clean','live1','live2'):
        rr=[r for r in rows if r['phase']==phase and int(r['cached'])>0]
        a={f:statistics.mean(float(r[f]) for r in rr) for f in ('prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms')}
        if phase=='clean':ref=a['window_ms']
        out.append(dict(k=k,phase=phase,runs=len(rr),tokens=rr[0]['generated'],windows=rr[0]['windows'],cached=rr[0]['cached'],save=100*(1-a['window_ms']/ref),**a))
        print(k,phase,*(round(out[-1][f],4) for f in ('window_ms','save','ttft_s','visible_s','wall_s')))
with (root/'short.csv').open('w') as f:
    c=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n');c.writeheader();c.writerows(out)
