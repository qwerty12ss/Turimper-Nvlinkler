from pathlib import Path
import numpy as np,os,sys,json,csv
home=Path(__file__).parent.resolve()
src=Path(os.environ['p'])/'tp2-hc-g-1214'
rows=[]
for rank in [0,1]:
    weights=np.memmap(src/f'hc-weights-{rank}.bin',mode='r',dtype='<f2')
    dims=json.loads((src/f'hc-weights-{rank}.json').read_text())
    offset=0
    for i,_,_,_,shapes in dims:
        for j,s in enumerate(shapes):
            x=weights[offset:offset+int(np.prod(s))]
            offset+=len(x)
            if j==0:continue
            u=x.view('<u2')&32767
            low=(u&7)!=0
            high=u>=16384
            for n in (32,128,256,512):
                m=u.reshape(-1,n)
                mx=m.max(1);nz=low.reshape(-1,n).any(1)
                # original direct 12bit when all w<2 and low3 zero. Else test w*8 < 2 (all w<.25).
                can=(mx<16384)&~nz
                can8=(mx<13312)
                eligible=can|can8
                rows.append(dict(rank=rank,layer=i,j=j,size=len(x),k=s[1],width=n,high=int(high.sum()),low=int(low.sum()),blocks=len(mx),regular=int(can.sum()),shifted=int((can8&~can).sum()),exceptions=int((~eligible).sum())))
for j in (1,2):
    for n in (32,128,256,512):
        group=[r for r in rows if r['width']==n and r['j']==j]
        print(j,n,*[sum(r[k] for r in group) for k in ('blocks','regular','shifted','exceptions','low','high')],flush=True)
with (home/'stats.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
