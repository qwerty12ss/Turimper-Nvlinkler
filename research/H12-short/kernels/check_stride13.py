import itertools
from collections import Counter
from gen_stride13 import variants
seen=set()
for key,f,kind,u,m,lay,sparse in variants():
    assert key not in seen;seen.add(key)
    L=4//f;coords=[]
    for sub,t in itertools.product(range(f),range(256)):
        lane=t%32;part=t>>6
        g=lane//4;side=(t%64)//32
        prev_g=sub*(8//f)+(g//f if kind==0 else g%(8//f))
        begin=L*(g%f if kind==0 else g//(8//f))
        q=part if lay==3 else part>>1
        if q>=L:continue
        row=(lane%4)*2+side
        for h in (range(2) if lay==3 else [part&1]):
            col=prev_g+(begin+q)*16+h*8
            coords.append((row,col))
    assert Counter(coords)==Counter(itertools.product(range(8),range(64)))
print(len(seen),'warp decompositions valid, each covers 8 x 64 for both projections exactly once')
