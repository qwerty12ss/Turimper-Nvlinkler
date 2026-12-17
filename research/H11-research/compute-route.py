"""CPU contract test for the top-8 selector only, post-softmax, contiguous lanes."""
import numpy as np
def check(x):
    assert x.dtype==np.float32 and x.shape[1]==256 and np.all(np.isfinite(x))
    assert np.min(x)>=0 and not np.signbit(x).any()
    # Increasing nonnegative IEEE754 bits, +1 reserves zero for a deleted item.
    q=x.view(np.uint32).reshape(-1,32,8)+np.uint32(1)
    ref=np.argsort(-x,axis=1,kind='stable')[:,:8]
    rows=np.arange(len(x))
    for j in range(8):
        best_slot=q.argmax(axis=2)
        keys=np.take_along_axis(q,best_slot[...,None],axis=2)[...,0]
        # Five XOR/shuffle-max stages. The first maximal lane equals ffs(ballot)-1.
        best=keys.copy()
        for d in (16,8,4,2,1):
            best=np.maximum(best,best[:,np.arange(32)^d])
        lane=(keys==best).argmax(axis=1)
        slot=best_slot[rows,lane]
        actual=lane*8+slot
        assert np.array_equal(actual,ref[:,j])
        assert np.array_equal((best[:,0]-np.uint32(1)).view(np.float32),x[rows,actual])
        q[rows,lane,slot]=np.uint32(0)
    return len(x)
if __name__=='__main__':
    rng=np.random.default_rng(20261216)
    n=0
    for i in range(256):
        x=np.zeros((256,256),dtype=np.float32)
        x[:,i]=x[np.arange(256),np.arange(256)]=1
        n+=check(x)
    for count in (1,2,7,8,16,256):
        n+=check(rng.integers(0,count,(1024,256)).astype(np.float32)/np.float32(count))
    u=rng.integers(0,0x3f800001,(4096,256),dtype=np.uint32)
    n+=check(u.view(np.float32))
    print('post-softmax rows',n,'selected IDs',8*n,'mismatches',0)
