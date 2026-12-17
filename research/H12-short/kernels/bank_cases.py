"""Disjoint stage-7 cases with different scatter conflicts on the second 192 requests."""
from cache_cpu import PERF,np,FMTS,ROUND,seed,step
def windows():
    for k in (128,256,512):
        seq=np.load(PERF/f'tp2-sm75-1213/T{k}/routes.npy',mmap_mode='r')[:384].astype('i4')
        assert len(seq)==384
        state=seed()
        for ids in seq[:192]:step(state,ids)
        origin=state.copy()
        tail=seq[192:]
        pressure=[];miss=[]
        for ids in tail:
            m,_=step(state,ids)
            miss.append(int(m.sum()))
            counts=np.zeros((38,2,256,2),dtype='u1')
            raw=ids[1:39].reshape(38,64)
            np.add.at(counts,(np.arange(38)[:,None],(np.arange(64)//8)&1,raw,np.arange(64)&1),1)
            phases=counts.max(axis=-1)
            pressure.append(float(phases.sum()/np.count_nonzero(phases)))
        pressure=np.array(pressure);miss=np.array(miss)
        def select(ids,q):
            a=np.flatnonzero(ids)
            b=a[np.argsort(pressure[a],kind='stable')]
            return int(b[int(q*len(b))])
        pick=[select(miss==0,.5),select(miss==0,.05),select(miss==1,.95),select(miss>=2,.6)]
        assert len(set(pick))==4
        state=origin
        chosen={}
        for w,ids in enumerate(tail):
            if w not in pick:step(state,ids);continue
            before=state.copy()
            m,physical=step(state,ids)
            idx=pick.index(w)
            v=ids[1:39].reshape(38,64)
            fmt=FMTS[1:39]
            nv=sum((f[np.unique(row)]>=0).sum() for f,row in zip(fmt,v))
            q=int(sum(len(np.unique(row)) for row in v));n4=int(nv)
            for l in range(1,39):
                if not m[l]:continue
                n=m[l];a=256+2*ROUND[l]
                victims=state[l,a:a+n]
                old=before[l,256+victims]
                row=v[l-1]
                requested=row[fmt[l-1,row]<0]
                assert len(requested)>0 and not set(old).intersection(requested)
            meta=dict(k=k*100+idx,archive=k,window=w+192,phase='holdout' if idx else 'screen',
                  misses=int(m.sum()),miss_layers=int((m>0).sum()),unique=q,n8=q-n4,n4=n4,
                  bank_pressure=float(pressure[w]))
            chosen[idx]=meta,ids,before,state.copy(),physical.copy()
        for i in range(4):yield chosen[i]
if __name__=='__main__':
    for m,*_ in windows():print(m['k'],m['window'],m['misses'],m['unique'],round(m['bank_pressure'],3))
