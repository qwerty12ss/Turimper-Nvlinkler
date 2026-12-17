"""Exhaustive integer equivalence for FP8 pair and scale unpack. CPU only."""
import numpy as np
def inputs():
    i=np.arange(65536,dtype='u4')
    x=(i&255)|((i>>8)<<16)
    x|=((~x)&0x00ff00ff)<<8
    sc=i|((i^0xffff)<<16)
    return x,sc
def reference():
    x,sc=inputs()
    def raw(v):return (v&0x80008000)|((v&0x7f007f00)>>1)
    def twice(v):return (v&65535)*65537
    def nv(v):return twice((v&255)<<7)
    return np.stack((raw(x<<8),raw(x),twice(sc),twice(sc>>16),nv(x),nv(x>>16),nv(x>>8),nv(x>>24)))
def perm(x,m):
    v=np.zeros_like(x)
    for i in range(4):
        idx=(m>>(4*i))&15
        b=((x>>(8*idx))&255) if idx<4 else np.zeros_like(x)
        if idx>=8:
            assert idx<12
            b=((x>>(8*(idx&3)+7))&1)*255
        v|=b<<(8*i)
    return v
def candidate():
    x,sc=inputs()
    def raw(v,m):return (perm(v,m)<<7)&0xbf80bf80
    def nv(v,m):return perm(v,m)<<7
    return np.stack((raw(x,0xa280),raw(x,0xb391),perm(sc,0x1010),perm(sc,0x3232),
                     nv(x,0x4040),nv(x,0x4242),nv(x>>8,0x4040),nv(x>>8,0x4242)))
if __name__=='__main__':
    a,b=reference(),candidate()
    assert a.dtype==b.dtype=='u4'
    assert np.array_equal(a,b)
    print(a.shape,a.dtype,'bitdiff',np.count_nonzero(a^b))
