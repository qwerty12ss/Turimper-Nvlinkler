"""H14, offline slot-level model. Never imports the serving runtime or saves IDs."""
import csv,json,random,sys
from pathlib import Path
from statistics import median

def data(root,r):
    get=lambda name:json.loads((root/name).read_text())
    m=get('mix.json')
    dec=get(f'state/layout{r}.json')
    pre=get(f'state/prelayout{r}.json')
    assert m['pct']==30 and sum(dec['cap'])==m['fp8slots']==6912
    assert sum(pre['cap'])==7168 and pre['full']==0
    assert len(dec['cap'])==len(pre['cap'])==len(m['ids'])==40
    out=[]
    start=0
    for l,n in enumerate(dec['cap']):
        ex=set(range(256))-set(m['ids'][l])
        p=pre['cap'][l]
        assert set(pre['order'][l][:p])==ex and len(ex)==p
        seed=dec['seed'][l]
        assert len(set(seed))==len(seed)==n and set(seed)<=ex
        base=min(start,6912-256)
        off=start-base
        room=[i for i in range(base,base+256) if not start<=i<start+n]
        ext=room[:p-n]
        assert 0< len(ext)==p-n<=64
        assert off==0 if l!=39 else off==28
        out.append((l,start,n,seed,base,ext,sorted(ex)))
        start+=n
    assert start==6912
    return out

def restore_plan(src,dst):
    # All slots in dst have exactly one source. Paths end at a row that was
    # never used as a source. Cycles use one temporary row, no global shuffle.
    moves={d:src[e] for d,e in dst.items() if src[e]!=d}
    plan=[]
    remaining=set(moves)
    for first in sorted(remaining-set(moves.values())):
        at=first
        while at in remaining:
            plan.append((at,moves[at]))
            remaining.remove(at)
            at=moves[at]
    while remaining:
        first=at=min(remaining)
        plan.append((-1,first))
        while True:
            remaining.remove(at)
            s=moves[at]
            if s==first:
                plan.append((at,-1))
                break
            plan.append((at,s))
            at=s
    return plan

def trial(views,rng,steps):
    live=[]
    for l,start,n,seed,base,ext,allids in views:
        a=list(seed)
        missing=sorted(set(allids)-set(seed))
        if steps<0:
            a=rng.sample(allids,n)
        else:
            for j in range(steps):
                i=rng.randrange(n)
                k=rng.randrange(len(missing))
                a[i],missing[k]=missing[k],a[i]
        live.extend((l,e) for e in a)
    assert len(live)==6912
    expect=[(l,e) for l,_,_,seed,*_ in views for e in seed]
    count=0
    for l,start,n,seed,base,ext,allids in views:
        before=live.copy()
        local=[e for _,e in live[start:start+n]]
        assert len(set(local))==n and set(local)<=set(allids)
        absent=sorted(set(allids)-set(local))
        backup=[live[i] for i in ext]
        for j,e in zip(ext,absent,strict=True):live[j]=(l,e)
        bind={e:start+i for i,e in enumerate(local)}
        bind.update(zip(absent,ext))
        assert set(bind)==set(allids) and len(set(bind.values()))==len(allids)
        for e,pos in bind.items():
            assert base<=pos<base+256 and live[pos]==(l,e)
        # 256 scale rows. Fill never-referenced positions with NVFP4 IDs to
        # form a bijection. Map back to canonical order + offset decode seeds.
        order=[None]*256
        for e,pos in bind.items():order[pos-base]=e
        other=iter(sorted(set(range(256))-set(allids)))
        order=[e if e is not None else next(other) for e in order]
        inverse={e:i for i,e in enumerate(order)}
        assert len(inverse)==256
        target=list(range(256))
        target[start-base:start-base+n]=seed
        assert [order[inverse[e]] for e in target]==target
        # Simulate abort just before projection. A real failure inside seed()
        # must invalidate the entire snapshot on both ranks.
        cancel=live.copy()
        for i,b in zip(ext,backup):cancel[i]=b
        assert cancel==before
        plan=restore_plan(bind,dict(enumerate(seed,start)))
        tmp=None
        for dst,src in plan:
            if dst==-1:tmp=live[src]
            else:live[dst]=live[src] if src!=-1 else tmp
        count+=len(plan)
        for i,b in zip(ext,backup):live[i]=b
        assert live[:start]==before[:start] and live[start+n:]==before[start+n:]
        assert live[start:start+n]==expect[start:start+n]
    assert live==expect
    return count

def run(root):
    rng=random.Random(1416)
    rows=[]
    for rank in [0,1]:
        views=data(root,rank)
        extra=[len(v[5]) for v in views]
        assert sum(extra)==256 and max(extra)==28
        for steps in [0,1,3,7,30,128,-1]:
            z=[trial(views,rng,steps) for _ in range(12)]
            rows.append(dict(rank=rank,evictions_per_layer=steps,trials=len(z),
                max_backup_rows=max(extra),h2d_rows=sum(extra),restore_min=min(z),
                restore_median=median(z),restore_max=max(z),
                d2d_mib=(2*sum(extra)+median(z))*1.5,ok=True))
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':run(Path(sys.argv[1]))
