"""Model-check the token-list update, feature fitter and diagnostic reader on CPU only.
This exercise does not execute CUDA code or benchmark the model.
"""
import numpy as np
from random import Random
from fit import estimate

def ring(use, seed):
    rand = Random(seed)
    cap, aux = 512, 32
    # Slot numbers are already in ring order. Only replaceable positions are modelled.
    head=list(range(cap))
    resident=set(head)
    speculative={}
    latest=[None]*aux
    c=s=used=0
    for _ in range(5000):
        batch=[]
        for i in range(rand.randrange(1,9)):
            if speculative and rand.random()<.30:
                batch.append(rand.choice(list(speculative)))
            else:
                batch.append(rand.randrange(4096))
        before=head.copy()
        updates=[]
        for t in batch:
            forecast=speculative.get(t)
            if t in resident and (forecast is None or not use):
                continue
            if not use and forecast is not None:
                del speculative[t]
                used+=1
            k=c%(cap-aux if use else cap)
            c+=1
            old=head[k]
            if use and forecast is not None:
                w=cap-aux+forecast
                assert head[w]==t
                head[w]=old
                updates.append((w,old))
                del speculative[t]
                used+=1
            else:
                resident.remove(old)
                resident.add(t)
            head[k]=t
            updates.append((k,t))
        guess=rand.randrange(4096)
        if guess not in resident and guess not in speculative:
            at=s%aux
            s+=1
            prev=latest[at]
            if speculative.get(prev)==at:
                del speculative[prev]
            latest[at]=guess
            speculative[guess]=at
            if use:
                w=cap-aux+at
                resident.remove(head[w])
                head[w]=guess
                resident.add(guess)
                updates.append((w,guess))
        for w,t in updates:
            before[w]=t
        assert before==head and len(updates)<=17
        assert resident==set(head) and len(resident)==cap
        assert set(speculative).isdisjoint(head[:cap-aux])
        if use:
            assert all(head[cap-aux+j]==t for t,j in speculative.items())
        else:
            assert set(speculative).isdisjoint(resident)
    assert c>20*cap and s>20*aux and used>100
    return c,s,used

def calibration():
    rng=np.random.default_rng(42)
    x=np.zeros((6000,36))
    x[:,0]=rng.integers(0,56,len(x))
    x[:,1]=rng.integers(-5,16,len(x)).clip(-1,15)
    x[:,4:20]=rng.normal(size=(len(x),16))
    x[:,4:20]-=x[:,4:20].max(axis=1,keepdims=True)
    x[:,20:]=rng.uniform(-1,1,(len(x),16))
    for part in [x, x[x[:,0]==1],x[x[:,1]<0]]:
        t,report=estimate([part])
        assert (t[:56]>0).all() and (t[:56]<1).all()
        assert t.nbytes==240
        assert report['train_coverage_nll_baseline']>=report['train_coverage_nll_fit']
        assert all(m['train_nll_baseline']>=m['train_nll_fit']-1e-8 for m in report['ranking'])
        identity,_=estimate([part],coverage_blend=0,ranking_blend=0)
        np.testing.assert_array_equal(identity[:56],np.tile(np.repeat(np.array([.95,.72],np.float32),4),7))
        assert not identity[56:].any()

if __name__=='__main__':
    for active in (False,True):
        print('auxiliary replacements',active,'ring advances, guesses, later seen',ring(active,806))
    calibration()
    print('CPU invariants passed')
