"""Recompute aggregates using the archived CSVs. No imports from the engine and no GPU."""
import csv, math, statistics as st, collections, random
from pathlib import Path
here=Path(__file__).resolve().parents[1]
P=here/'data'
def records(path):
    with (P/path).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (P/name).open('w') as f:
        w=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def group(rows,*cols):
    m=collections.defaultdict(list)
    for r in rows:m[tuple(r[c] for c in cols)].append(r)
    return m
def median(rr,k):return st.median(float(r[k]) for r in rr)
def p95(rr,k):
    return sorted(float(r[k]) for r in rr)[math.ceil(len(rr)*.95)-1]
def ci(arr):
    rnd=random.Random(741)
    md=sorted(st.median(rnd.choices(arr,k=len(arr))) for _ in range(5000))
    return [md[i] for i in [125,4874]]
timings=[];pairs=[]
for i,suffix in enumerate(['','2','3'],1):
    audit=records(f'audit{suffix}.csv')
    for a in audit:
        assert int(a['repeat_diff'])==0 and a['miss']==a['expected_miss']
        assert int(a['wrong_id'])==int(a['strict_error'])+int(a['ties'])
        if a['mode'] not in ['ray_plane','ray_cell']:assert not int(a['wrong_id'])
    times=records(f'times{suffix}.csv')
    for (scene,mode,n,batch),rr in sorted(group(times,'scene','mode','n','batch').items()):
        assert sorted(int(r['rep']) for r in rr)==list(range(21))
        timings.append(dict(run=i,scene=scene,mode=mode,n=n,batch=batch,samples=len(rr),
                        gpu_us=median(rr,'gpu_us'),gpu_p95_us=p95(rr,'gpu_us'),submit_wait_us=median(rr,'submit_wait_us'),submit_wait_p95_us=p95(rr,'submit_wait_us')))
    for (scene,n),rr in sorted(group([r for r in times if r['batch']=='1'],'scene','n').items()):
        if scene.startswith('planes'):continue
        d=group(rr,'mode')
        a=next(k for k in d if k[0].startswith('ray_'))
        b=min((k for k in d if k!=a and k[0]!='xor'),key=lambda k:median(d[k],'gpu_us'))
        def values(key):return [float(t['gpu_us']) for t in sorted(d[key],key=lambda x:int(x['rep']))]
        diff=[x-y for x,y in zip(values(b),values(a))]
        lo,hi=ci(diff)
        pairs.append(dict(run=i,scene=scene,n=n,ray=a[0],control=b[0],ray_us=median(d[a],'gpu_us'),control_us=median(d[b],'gpu_us'),
                     paired_diff_us=round(st.median(diff),4),lo=round(lo,4),hi=round(hi,4),wins=sum(x>0 for x in diff)))
save('summary.csv',timings);save('pairs.csv',pairs)
mixed=[]
for (load,),rr in group(records('mixed.csv'),'load').items():
    m=group(rr,'order')
    def values(k):return [float(t['host_us']) for t in sorted(m[k,],key=lambda x:int(x['rep']))]
    v=values('vk');c=values('cuda')
    for k in ['cuda_vk','vk_cuda']:
        both=values(k)
        assert len(both)==len(c)==len(v)==17
        diff=[z-x-y for x,y,z in zip(c,v,both)]
        pct=[100*e/(x+y) for e,x,y in zip(diff,c,v)]
        lo,hi=ci(pct)
        mixed.append(dict(load=load,order=k,cuda_us=st.median(c),vk_us=st.median(v),both_us=st.median(both),
           median_extra_us=round(st.median(diff),2),median_extra_pct=round(st.median(pct),3),lo=round(lo,3),hi=round(hi,3),
           slower=sum(x>0 for x in diff)))
save('mixed_summary.csv',mixed)
out=[]
for file,cols in [('value',['windows','hit','same_nn','stopped','stop_hits','outside','found','extra','available']),
                  ('selectivity',['queries','pairs','box','ball','residual'])]:
    rows=records(file+'.csv')
    totals=[]
    for category in ['all','train','test','hold']:
        for (method,),rr in group([r for r in rows if category=='all' or r['group']==category],'method').items():
            totals.append(dict(group=category,method=method,**{k:sum(int(r[k]) for r in rr) if rr[0][k] else '' for k in cols}))
    save(file+'_totals.csv',totals)
    assert sum(int(x[cols[0]]) for x in totals if x['group']=='all')==20457*len(set(r['method'] for r in rows))
# Freeze the controls selected by tag. Only read the shared engine CSV when taking a new snapshot.
if not (P/'controls.csv').exists():
    archive=here.parents[1]/'qwen4-fp8-sm75-tp2/mixed75/h/h15/data'
    rr=records(archive/'short.csv')
    keys='tag k phase image_tokens cached prompt generated prefill_s prefill_uncached_tps ttft_s visible_s decode_tps window_ms accepted_pct wall_s'.split()
    runs=[{k:r[k] for k in keys} for r in rr if r['tag'] in [f'f{x}-{y}' for x in (128,256,512) for y in ('000-fox-10','003-fox-18','004-fox-18')]]
    assert len(runs)==9 and all(r['phase']=='clean' and int(r['image_tokens'])==1024 for r in runs)
    save('controls.csv',runs)
    runs=[r for r in records(archive/'windows.csv') if r['tag'].startswith('links14confirm') and r['tag'].endswith('fox-18') and int(r['window'])>1]
    save('control_windows.csv',runs)
for (k,),rr in group(records('controls.csv'),'k').items():
    cold,*warm=sorted(rr,key=lambda r:r['tag'])
    out.append(dict(k=k,cold_s=round(float(cold['prefill_s']),4),cold_tps=round(float(cold['prefill_uncached_tps']),2),
               **{key:round(median(warm,key),5) for key in ['cached','prompt','generated','prefill_s','ttft_s','visible_s','decode_tps','window_ms','accepted_pct','wall_s']}))
save('controls_summary.csv',out)
out=[]
for (tag,),rr in group(records('control_windows.csv'),'tag').items():
    assert {r['rank'] for r in rr}=={'0','1'}
    out.append(dict(tag=tag,n=len(rr),**{k:round(st.mean(float(r[k]) for r in rr),3) for k in list(rr[0])[3:]}))
save('window_summary.csv',out)
print('OK',len(timings),'timing groups,',len(pairs),'pairs')
