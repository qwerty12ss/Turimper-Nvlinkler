"""Independent algebraic test of every bit placement in C12 storage."""
import numpy as np
rng=np.random.default_rng(128013)
low=0x00070007;high=0x40004000;keep=0xbff8bff8
def codec(v):
    assert v.shape[-1]==16 and v.dtype==np.uint32
    p=v[:,:12].copy()
    for i in range(4):
        z=v[:,12+i]
        p[:,3*i+0]|=((z>>3)&low)|((z<<2)&high)
        p[:,3*i+1]|=((z>>6)&low)|((z<<1)&high)
        p[:,3*i+2]|=((z>>9)&low)|((z>>1)&high)
    w=np.empty_like(v)
    w[:,:12]=p&keep
    for i in range(4):
        a,b,c=p[:,3*i:3*i+3].T
        w[:,12+i]=(((a&low)<<3)|((b&low)<<6)|((c&low)<<9)
                 |((a&high)>>2)|((b&high)>>1)|((c&high)<<1))
    return w
z=np.array([i for i in range(32) if keep & 1<<i])
x=np.zeros((16*24,16),np.uint32)
for i in range(len(x)):x[i,i//24]=1<<int(z[i%24])
assert np.array_equal(x,codec(x))
y=rng.integers(0,1<<32,(65536,16),dtype=np.uint32)&keep
assert np.array_equal(y,codec(y))
print('exact',len(x),'basis vectors and',len(y),'random packets')
