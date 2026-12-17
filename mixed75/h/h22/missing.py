"""Decode the full head for every missing ID at a verified first failure on real1."""
from offline import *
import summary,time
def go():
    f=Frozen();items=[]
    for r,d in samples():
        i,j,path,ids,gold,parent,hit,avail=fields(d)
        bad=(d['n'][i]==j+1)&~hit.any(1)
        if not bad.any():continue
        for a,b,y in zip(i[bad],j[bad],gold[bad]):
            items.append((r['idx'],b,int(y),np.copy(d['h'][a,b]),np.copy(d['ids'][a,b]),np.copy(d['unary'][a,b])))
    assert len(items)==847
    start=time.perf_counter()
    idx,slot,y,h,ids,score=map(np.array,zip(*items))
    h=as_cpu(h)
    w=f.rows(t.from_numpy(y[:,None]))
    gt=dot_rows(w,h).flatten()
    raw=dot_rows(f.rows(t.from_numpy(ids)),h)
    print('check top16 median,p95,max',np.percentile(np.abs(raw.numpy()-score),[50,95,100]))
    best=t.full((len(h),16),-float('inf'))
    rank=t.zeros(len(h),dtype=t.long)
    rank_lo=rank.clone();rank_hi=rank.clone()
    first=t.zeros_like(gt)
    for begin in range(0,V,4096):
        w=to_fp32(np.array(f.head[begin:begin+4096],copy=True))
        z=h@w.T
        mask=np.flatnonzero((y>=begin)&(y<begin+len(w)))
        first[mask]=z[mask,y[mask]-begin]
        z[mask,y[mask]-begin]=gt[mask]
        rank+=(z>gt[:,None]).sum(1)
        rank_lo+=(z>gt[:,None]+.025).sum(1)
        rank_hi+=(z>=gt[:,None]-.025).sum(1)
        best=t.cat([best,z.topk(16,sorted=False).values],1).topk(16).values
    print('reround',float((gt-first).abs().max()),'seconds',time.perf_counter()-start)
    out=[]
    for j in range(8):
        mask=t.from_numpy(slot==j-1) if j else t.ones_like(gt,dtype=t.bool)
        def count(c):return int((c&mask).sum())
        margin=(best[:,-1]-gt)
        row=dict(slot=j,n=int(mask.sum()),top1=count(rank<1),top16=count(rank<16),possible16=count(rank_lo<16),
            stable16=count(rank_hi<=16),top64=count(rank<64),top256=count(rank<256),top1024=count(rank<1024),
            median_rank=int(rank[mask].median())+1,median_margin=float(margin[mask].median()),gap01=count(margin<.1),gap1=count(margin<1))
        out.append(row)
    summary.write('missing.csv',out)
    print(out[0])
go()
