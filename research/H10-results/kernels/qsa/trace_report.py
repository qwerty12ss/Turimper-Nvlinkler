"""Read the optional paired S-graph lab markers. Units are microseconds."""
import numpy as np
from pathlib import Path
import argparse, csv
p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('--csv',type=Path)
args=p.parse_args()
out=[]
def add(name,v):
    qs=np.percentile(v,[50,95,99,100])
    out.append(dict(run=run,stage=name,n=len(v),mean_us=round(v.mean(),4),
                    **{a:round(b,4) for a,b in zip(['p50_us','p95_us','p99_us','max_us'],qs)}))
for a in sorted(args.folder.glob('s*-r0.npy')):
    run=a.stem[:-3]
    b=a.with_name(run+'-r1.npy')
    if not b.exists():continue
    values=[np.load(f,allow_pickle=False) for f in (a,b)]
    if values[0].shape!=values[1].shape:raise RuntimeError('Mismatched call counts: '+run)
    # Subtract timestamps on the same device only. Comparing two local
    # durations needs no alignment of two unrelated clock origins.
    span=np.stack([np.diff(x,axis=1)*.001 for x in values],axis=0)
    if np.min(span)<0:raise RuntimeError('Invalid event ordering: '+run)
    for r in range(2):
        for i,k in enumerate(['score_overlay','local_select','allgather_or_publish','merge_retire']):
            add('rank'+str(r)+'_'+k,span[r,:,i])
        add('rank'+str(r)+'_all',span[r].sum(axis=1))
    add('abs_collective_duration_diff',np.abs(span[0,:,2]-span[1,:,2]))
    add('abs_precollective_duration_diff',np.abs(span[0,:,:2].sum(axis=1)-span[1,:,:2].sum(axis=1)))
    add('pair_min_collective_duration',np.min(span[:,:,2],axis=0))
for r in out:print(r)
if args.csv and out:
    with args.csv.open('w') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)

