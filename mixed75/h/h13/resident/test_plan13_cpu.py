"""Property tests for optional CPU planner. Argument is path to H12 engine."""
import os, json, statistics, random, sys, timeit
from pathlib import Path
src=Path(sys.argv[1])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(src))
import resident13 as r, plan13
ref=r._plan
plan13.install(r)
for rank in (0,1):
    read=lambda name:json.loads((src/'state'/f'{name}{rank}.json').read_text())
    pre,dec=read('prelayout'),read('layout')
    order,cap=pre['order'],pre['cap']
    hot=[set(row[:n]) for row,n in zip(order,cap)]
    tgt=dict(cap=[0]+cap[1:],seed=[[]]+[order[l][:cap[l]] for l in range(1,40)])
    rng=random.Random(42+rank)
    def trial(live):
        meta=[]
        for row in live:
            inv=[-1]*256
            for i,e in enumerate(row):inv[e]=i
            meta.append(inv+row+[-1]*(256-len(row)))
        return meta
    for test in range(129):
        live=dec['seed'] if not test else [rng.sample(sorted(row),n) for row,n in zip(hot,dec['cap'])]
        meta=trial(live)
        a,b=(fn(meta,dec['cap'],hot,tgt) for fn in (ref,r._plan))
        assert a[0]==b[0].tolist() and a[1:]==b[1:]
        l=rng.randrange(40)
        k=rng.randrange(256+dec['cap'][l])
        meta[l][k]=-3
        assert ref(meta,dec['cap'],hot,tgt) is None and r._plan(meta,dec['cap'],hot,tgt) is None
    meta=trial(dec['seed'])
    ts=[]
    for fn in (ref,r._plan):
        samples=timeit.repeat(lambda:fn(meta,dec['cap'],hot,tgt),number=1,repeat=31)
        ts.append(round(statistics.median(samples)*1000,3))
    print(rank,'129 exact plans, 129 rejected invalid snapshots. CPU planner ms, Python/C++',ts)
