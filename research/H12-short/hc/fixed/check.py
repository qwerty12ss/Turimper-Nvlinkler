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
            u=x.view('<u2')
            y=(x.astype(np.float32)*8).astype(np.float16)
            back=(y.astype(np.float32)/8).astype(np.float16)
            bad=np.count_nonzero((u^back.view('<u2')) | (y.view('<u2')&7))
            raw=np.count_nonzero(u&7)
            rows.append(dict(rank=rank,layer=i,j=j,size=len(x),k=s[1],raw=raw,bad=bad,max_scaled=float(np.max(y.view('<u2')&32767))))
    assert offset==len(weights)
for j in (1,2):
    run=[r for r in rows if r['j']==j]
    print(j,len(run),sum(r['size'] for r in run),sum(r['raw'] for r in run),sum(r['bad'] for r in run),sum(not r['bad'] for r in run),max(r['max_scaled'] for r in run),flush=True)
with (home/'weights.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
