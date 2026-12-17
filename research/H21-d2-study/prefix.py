"""EAL on a truncated teacher path. Compare using a paired CPU replay."""
import os
os.environ['LOSS']='eal'
from direct import *
def fp(v):return v.half().float()
def edge(h,w,parents,children):
    g=fp(h@fp(w).T)
    x=fp(parents*g[:,:,None,:]).reshape(-1,16,256)
    y=children.reshape(-1,16,256).transpose(1,2)
    return (t.bmm(x[:,:,:128],y[:,:128])+t.bmm(x[:,:,128:],y[:,128:])).view(-1,7,16,16)
def replay(d):
    n=int(d.mask.sum())
    hist=[np.load(tmp/f'{d.name}-{prefix}projection.npy',mmap_mode='r')for prefix in ('','eal-')]
    scores=np.broadcast_to(d.m['scores'][:n],(2,n,7,16,16)).copy()
    h=t.from_numpy(d.m['hidden'][:n]).float()
    ids=t.from_numpy(d.cand[:n]).long()
    parent=t.cat([t.from_numpy(d.m['ids'][:n,0]).long()[:,None,None].expand(-1,1,16),ids[:,:-1]],1)
    for begin in range(160,n,128):
        sl=slice(begin,begin+128)
        a,b=pr[parent[sl]],su[ids[sl]]
        g=edge(h[sl],p0,a,b)
        for arm,r in enumerate(hist):
            upd=t.from_numpy(r[(begin-32)//32].copy())
            scores[arm,sl]+=(edge(h[sl],upd,a,b)-g).numpy()
    assert np.isfinite(scores).all()
    base=d.accept[:n]
    matched=np.load(tmp/f'{d.name}-stale.npy',mmap_mode='r')[2]
    allacc=[]
    for z in [matched,*scores]:
        raw=d.raw.copy();raw[:n,112:1904]=z.reshape(n,-1).view('i')
        allacc.append(d.replay(raw=raw)[:n,0])
    gpu,ce,eal=allacc
    for name,sl in [('all',slice(None)),('early',slice(None,n//2)),('late',slice(n//2,None))]:
        a,b,c,g=base[sl],ce[sl],eal[sl],gpu[sl]
        rec=dict(name=d.name,group=d.group,segment=name,windows=len(a),gpu_ce_diff=(g!=b).sum(),archive=a.sum(),ce_delta=(b-a).sum(),eal_delta=(c-a).sum(),eal_gained=(c-a).clip(min=0).sum(),eal_lost=(a-c).clip(min=0).sum(),relative_ce=(c-b).sum())
        if name=='all':print(*rec.values(),flush=True)
        results.append(rec)
results=[]
for d in samples(['test','hold','train']):
    if d.name!='ledger':replay(d)
with open('data/prefix.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=results[0],lineterminator='\n');w.writeheader();w.writerows(results)
