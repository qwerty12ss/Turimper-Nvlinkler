"""Reconstruct local CUPTI kernel occupancy in time and build-to-build K7 intervals."""
import csv, json, re, sys
from pathlib import Path
import numpy as np
root, out = map(Path,sys.argv[1:])
traces=Path((root/'trace-path').read_text().strip())
windows=[]; summary=[]; kernels=[]; link=[]
def save(filename,table):
    with (out/filename).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
def profile(tag,rank,row):
    prefix=tag+f'-tp{rank}'
    f,=traces.glob(prefix+'-*.tsv')
    pre,u,post,v=map(int,(traces/(prefix+'.clk')).read_text().split())
    lines=f.read_text().splitlines()
    info=lines[0]
    for key in ('dropped','invalid','boundary_excluded','alloc_fail_process'):
        assert re.search(r'\b'+key+r'=0\b',info),info
    start,stop=map(int,re.findall(r'=(\d{17,})',info))
    table={int(a['id']):a for a in csv.DictReader(lines[1:],delimiter='\t')}
    ev=np.loadtxt(f.with_suffix('.events'),dtype='i8')
    ev=ev[np.argsort(ev[:,1],kind='stable')]
    assert sum(int(x['calls']) for x in table.values())==len(ev)
    worker=row['gpu'+str(rank)]
    ms=worker['ms']
    offset=worker['worker_epoch_ns']-start
    slack=worker['unpack_sync_epoch_ns']-worker['worker_epoch_ns']-round(ms['unpack']*1e6)
    origin=offset+max(0,slack)//2
    def select(pattern):
        return ev[np.isin(ev[:,0],[i for i,a in table.items() if pattern in a['kernel']])]
    def clip(a,b,label):
        assert a<b
        q=ev[(ev[:,1]<b)&(ev[:,2]>a)]
        l,r=np.maximum(q[:,1],a),np.minimum(q[:,2],b)
        full=int((r-l).sum())
        if len(r):
            occupied=int(np.maximum(0,r-np.maximum(l,np.r_[a,np.maximum.accumulate(r)[:-1]])).sum())
        else:occupied=0
        summary.append(dict(tag=tag,rank=rank,phase=label,ms=round((b-a)*1e-6,5),calls=len(q),
                            summed_kernel_ms=round(full*1e-6,5),union_ms=round(occupied*1e-6,5),
                            overlap_ms=round((full-occupied)*1e-6,5),
                            no_kernel_ms=round((b-a-occupied)*1e-6,5),
                            error_bound_us=round(slack/2e3,3) if slack>=0 else ''))
        total=np.bincount(q[:,0],weights=(r-l))
        calls=np.bincount(q[:,0])
        for i in np.argsort(-total)[:220]:
            if not total[i]:break
            x=table[i]
            kernels.append(dict(tag=tag,rank=rank,phase=label,kernel_id=i,calls=calls[i],
                                summed_kernel_ms=round(total[i]*1e-6,6),grid='x'.join(x['grid_'+c] for c in 'xyz'),
                                threads='x'.join(x['block_'+c] for c in 'xyz'),symbol=x['kernel'][:255]))
    bounds=['begin','prepared','last_chunk','handoff','first_id','end']
    for a,b in zip(bounds,bounds[1:]):
        clip(max(0,origin+round(ms[a]*1e6)),min(stop-start,origin+round(ms[b]*1e6)),a+'-'+b)
for path in sorted((root/'results').glob('links14*/results.jsonl')):
    row=json.loads(path.read_text().splitlines()[0])
    for rank in [0,1]:profile(row['tag'],rank,row)
save('timeline.csv',summary)
save('kernels.csv',kernels)
for r in summary:
    if r['phase']=='prepared-last_chunk':print(r)
