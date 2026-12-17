"""CPU-only bank mapping of mixed W2. Structural counts, never device timings."""
from cache_cpu import FMTS,PERF,HERE,np
import csv
rows=[]
for k in (128,256,512):
    raw=np.load(PERF/f'tp2-sm75-1213/T{k}/routes.npy',mmap_mode='r')
    tx=np.zeros((4,5),dtype='i8')
    for j in range(0,len(raw),20):
        x=raw[j:j+20,1:39].astype('i4').reshape(-1,8,8)
        assert np.all(np.diff(np.sort(x,axis=2),axis=2)>0)
        # One warp writes one expert and one row parity z at a time.
        for z in range(2):
            v=x[:,z::2].reshape(-1,32)
            pos=np.arange(len(v),dtype='i4')[:,None]
            slot=np.arange(32,dtype='i4')[None,:]%8
            for typ,q,b in ((0,slot&1,2),(1,slot&3,4),(2,np.arange(32,dtype='i4')[None,:]//8,4)):
                hist=np.zeros((len(v),256,b),dtype='u1')
                np.add.at(hist,(pos,v,q),1)
                c=np.bincount(hist.max(2).ravel(),minlength=5)
                tx[typ]+=c
            # active rows count
            present=np.zeros((len(v),256),dtype='u1')
            np.add.at(present,(pos,v),1)
            tx[3]+=np.bincount(present.ravel(),minlength=5)
    assert np.all(tx.sum(1)==tx[0].sum()) and tx[2,2:].sum()==0
    assert (tx[:,0]==tx[0,0]).all()
    for i,tag in enumerate(('float16cols','half2','rotated','active')):
        d=tx[i,1:]
        t=dict(k=k,scheme=tag,one=d[0],two=d[1],three=d[2],four=d[3],
               active=int(d.sum()),multi_pct=float(d[1:].sum()*100/d.sum()),
               mean=float((d*np.arange(1,5)).sum()/d.sum()))
        rows.append(t)
        print(k,tag,t['active'],round(t['mean'],3),round(t['multi_pct'],3),flush=True)
with (HERE/'banks2.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
