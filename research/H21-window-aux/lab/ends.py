from capacity import *
import inspect
code=inspect.getsource(C.step).replace('need[[0,39]]=False','').replace('meta[IDX[1:39],c[1:39]]=clock[1:39]','meta[IDX,c]=clock')
exec(code,vars(C))
def setall(n,outer):
 extra=setup(n)
 for i in [0,39]:
    C.SEED[i]=seed0[i]+(sorted(set(range(256))-set(seed0[i])) if outer else [])
    C.SLOTS[i]=len(C.SEED[i])
 assert np.all(((C.SLOTS+63)//64)*64==C.ROUND)
 return int(C.SLOTS.sum())-6912
if __name__=='__main__':
 rows=[]
 for k in (128,256,512):
    seq=np.load(C.PERF/f'tp2-sm75-1213/T{k}/routes.npy').astype('i4')
    setall(0,False)
    _,_,a,_=walk(seq)
    for label,idx in [('first',slice(None,16)),('last',slice(-16,None)),('all',slice(None))]:
        b=a[idx];v=b.sum(1)
        rec=dict(k=k,case=label,n=len(v),first=int(b[:,0].sum()),inner=int(b[:,1:39].sum()),last=int(b[:,39].sum()),total=int(v.sum()),avg=round(float(v.mean()),4))
        rows.append(rec);print(rec,flush=True)
 with open(F/'data/outer-cpu.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
