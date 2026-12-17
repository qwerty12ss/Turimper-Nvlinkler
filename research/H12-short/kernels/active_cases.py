"""Distinct slot-6 windows selected by actual single-row incidence. CPU only."""
import numpy as np
from cache_cpu import scenarios,FMTS,IDX,ROUND,SLOTS
def windows():
    for k in (128,256,512):
        seq,states,m,mapping,prior=scenarios(k)
        active=np.sort(seq[:,1:39].reshape(len(seq),38,64),axis=-1)
        total=(1+(active[:,:,1:]!=active[:,:,:-1]).sum(2)).sum(1)
        major=m.sum(1)
        clean=np.ones(len(seq),bool)
        clean[prior]=False
        def at(mask,q):
            a=np.flatnonzero(mask&clean)
            b=a[np.argsort(total[a],kind='stable')]
            j=int(b[len(b)*q//100]);clean[j]=False
            return j
        first=[at(major==0,50), at(major==0,90), at(major==1,35), at(major>=2,55)]
        # Choose a different set, including unusually broad and narrow single-row incidence.
        equal=(active[:,:,1:]==active[:,:,:-1])
        edge=np.zeros((len(seq),38,1),bool)
        singles=~(np.concatenate((equal,edge),axis=-1)|np.concatenate((edge,equal),axis=-1))
        single=singles.sum((1,2))
        density=single*100./total
        def by_usage(mask,q):
            a=np.flatnonzero(mask&clean)
            b=a[np.argsort(density[a],kind='stable')]
            j=int(b[len(b)*q//100]);clean[j]=False
            return j
        pick=[by_usage(major==0,50),by_usage(major==0,5),by_usage(major==1,95),by_usage(major>=2,45)]
        assert not set(first).intersection(pick) and len(set(pick))==4
        for idx,w in enumerate(pick):
            v=seq[w,1:39].reshape(38,64)
            fmt=FMTS[1:39]
            nv=sum((f[np.unique(ids)]>=0).sum() for f,ids in zip(fmt,v))
            q=int(total[w]);n4=int(nv)
            # If a replacement occurs, its victim must not be used by any query in this layer
            # before that same replacement is replayed. Each timed graph visits each layer once.
            for l in range(1,39):
                if not m[w,l]:continue
                n=m[w,l];a=256+2*ROUND[l]
                victims=states[w+1,l,a:a+n]
                old=states[w,l,256+victims]
                ids=v[l-1]
                requested=ids[fmt[l-1,ids]<0]
                assert len(requested)>0 and not set(old).intersection(requested)
            meta=dict(k=k*100+idx,archive=k,window=w,phase='holdout' if idx else 'screen',
                  misses=int(major[w]),miss_layers=int((m[w]>0).sum()),unique=q,n8=q-n4,n4=n4,single=int(single[w]),single_pct=float(density[w]))
            yield meta,seq[w],states[w],states[w+1],mapping[w]
if __name__=='__main__':
    for m,*_ in windows():print(m)
