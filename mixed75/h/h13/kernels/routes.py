"""Archived 8x8 expert routes and an explicit, synthetic 16..64 unique-expert sweep."""
from generate import BASE
import numpy as np
samples=BASE.parent/'tp2-ncu-5-1214/control'
tags={128:'jsonedit',256:'diffedit',512:'last'}
sizes=[256,256,1024,256,32768,32768,268435456,4194304,134217728,2097152,42467328,5308416,324,21233664,2654208,324]
def sample(k,rank):
    d=samples/f'sample-{tags[k]}-{rank}'
    assert int((d/'offset').read_text())==0
    assert [(d/str(i)).stat().st_size for i in range(16)]==sizes
    return d

def routes(k,rank):
    d=sample(k,rank)
    ids,fmt,mapping=[np.fromfile(d/str(i),dtype='i4') for i in (0,2,3)]
    def emit(source,ids,mapping):
        assert ids.size==64 and 0<=ids.min() and ids.max()<256 and all(len(set(row))==8 for row in ids.reshape(8,8))
        unique=np.unique(ids)
        assert fmt.min()==-1 and fmt.max()==80
        slots=np.unique(mapping[fmt[ids]<0])
        assert len(slots)==(fmt[unique]<0).sum() and slots.min()>=0 and slots.max()<256
        plan=np.zeros((64,4),dtype='u4')
        mask=0
        for row,e in enumerate(unique):
            positions=np.flatnonzero(ids==e)
            assert len(set(mapping[positions]))==1
            bits=sum(1<<int(i) for i in positions)
            plan[row]=[int(positions[0]),int(fmt[e])&0xffffffff,bits&0xffffffff,bits>>32]
            if fmt[e]>=0:mask|=bits
        count=np.asarray([len(unique),0,0xffffffff,mask&0xffffffff,0xffffffff,mask>>32],dtype='u4')
        info=dict(k=k,source=source,u=len(unique),nv=int((fmt[unique]>=0).sum()))
        return info,(plan.view('i4'),count.view('i4'),mapping)
    yield emit('capture',ids,mapping)
    # Replicate the NVFP4 proportion of the archived unique routes at each context.
    uniq=np.unique(ids)
    ratio=float((fmt[uniq]>=0).mean())
    rng=np.random.default_rng(1337+k)
    for u in rng.permutation(np.arange(16,65)):
        n4=int(round(u*ratio))
        nv=rng.choice(np.flatnonzero(fmt>=0),n4,replace=False)
        fp=rng.choice(np.flatnonzero(fmt<0),u-n4,replace=False)
        slots=np.zeros(256,dtype='i4')
        slots[fp]=rng.choice(160,u-n4,replace=False)
        pool=rng.permutation(np.concatenate((fp,nv)))
        ids=pool[np.arange(64)%u].astype('i4')
        for row in ids.reshape(8,8):rng.shuffle(row)
        yield emit('sweep',ids,slots[ids])

def offline():
    for k in tags:
        a,b=[list(routes(k,r)) for r in range(2)]
        assert len(a)==len(b)==50 and sorted(x['u'] for x,_ in a[1:])==list(range(16,65))
        for (xa,pa),(xb,pb) in zip(a,b):
            assert xa==xb and all(np.array_equal(i,j) for i,j in zip(pa,pb))
            plan,cnt,mp=pa
            mask=0
            for first,f,lo,hi in plan.view('u4')[:xa['u']]:
                bits=int(lo)|(int(hi)<<32)
                assert mask&bits==0 and bits&(1<<int(first))
                mask|=bits
            assert mask==2**64-1
        print('CPU mask tests OK',a[0][0],len(a),'cases/rank')
if __name__=='__main__':offline()
