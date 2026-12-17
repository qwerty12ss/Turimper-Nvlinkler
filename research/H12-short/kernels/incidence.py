"""CPU-only expert incidence by true archived requests. No model loads."""
import numpy as np,csv
from cache_cpu import FMTS, HERE, PERF
rows=[]
for k in (128,256,512):
    raw=np.load(PERF/f'tp2-sm75-1213/T{k}/routes.npy',mmap_mode='r')
    visits=np.zeros((2,9,5,3),dtype='i8')
    ids=np.arange(38)[None,:,None]
    for i in range(0,len(raw),32):
        v=raw[i:i+32,1:39].astype('i4').reshape(-1,38,64)
        assert v.min()>=0 and v.max()<=255
        batch=np.arange(len(v))[:,None,None]
        mask=np.zeros((len(v),38,256),dtype='u1')
        np.bitwise_or.at(mask,(batch,ids,v),(1<<np.arange(8,dtype='u1')).repeat(8))
        r,c,e=np.nonzero(mask)
        bits=mask[r,c,e]
        count=np.unpackbits(bits[:,None],axis=-1).sum(1)
        p=bits|(bits>>1)
        pairs=np.unpackbits((p&85)[:,None],axis=-1).sum(1)
        side=1+(((bits&85)>0)&((bits&170)>0))
        fmt=(FMTS[c+1,e]>=0).astype('i4')
        np.add.at(visits,(fmt,count,pairs,side),1)
    for x,label in ((visits[0],'FP8'),(visits[1],'NVFP4'),(visits.sum(0),'combined')):
        n=x.sum()
        v=dict(k=k,fmt=label,active=int(n),per_layer=float(n/(38*len(raw))),
               one=float(x[1].sum()*100/n),lower_two=float(x[1:3].sum()*100/n),
               pairs=float((x.sum((0,2))*np.arange(5)).sum()/n),
               sides=float((x.sum((0,1))*np.arange(3)).sum()/n))
        rows.append(v)
        print(k,label,*(f'{v[y]:.3f}' for y in ('per_layer','one','lower_two','pairs','sides')))
with (HERE/'incidence.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
