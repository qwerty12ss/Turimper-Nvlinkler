"""Exhaustive address proof, CPU only, one FP8 expert on a rank."""
import numpy as np
from gen_stripes import variants
spec=list(variants())
assert len(spec)==56==len(set(v[0] for v in spec))
for layout in range(4):
    lane=np.arange(32,dtype=np.int64)[:,None]
    g=lane//4;pair=lane%4
    i=np.arange(4)[None,:]
    bank=g//4 if layout&2 else g&1
    lower=(g&3 if layout&2 else g//2)*(2 if layout&1 else 1)
    delta=1 if layout&1 else 4
    prev=lower+(i//2)*delta
    seg=2*bank+i%2
    from_lane=4*prev+pair
    assert np.array_equal(np.sort((4*from_lane+seg).ravel()),np.arange(128))
    assert np.array_equal(np.sort((prev+16*seg+(pair//2)*8)[::2].ravel()),np.arange(64))
    # Every active position keeps the original B role, and lane mod 4 is unchanged in A.
    assert (from_lane%4==pair).all()
    # Restoring the original group/segment before reduction is also a bijection.
    for side in range(2):
        tid=side*32+4*prev+pair
        assert np.array_equal(np.sort((64*seg+tid).ravel()),np.arange(128)//32*64+32*side+np.arange(128)%32)
    groups=[]
    for block in (0,1):
        words=(4*lower+pair)*8+bank*4+block*32*delta
        sectors=words//8
        _,counts=np.unique(sectors,return_counts=True)
        assert len(counts)==16 and (counts==2).all()
        groups.append(words)
    assert np.array_equal(np.sort(np.concatenate(groups).ravel()),np.arange(64)*4)
    for stripe in range(8):
        for j in range(128):
            w0=stripe*256+j*2048
            s0=stripe*64+(j//8)*512
            # Two uint32 values per MMA and two uint16 scales, in the same order as before.
            prev_w=w0+from_lane*8+seg*2
            next_w=w0+(lower*4+pair)*8+bank*4+(i//2)*delta*32+(i%2)*2
            prev_s=s0+prev*8+seg*2
            next_s=s0+lower*8+bank*4+(i//2)*delta*8+(i%2)*2
            assert np.array_equal(prev_w,next_w) and np.array_equal(prev_s,next_s)
            assert prev_w.min()>=0 and prev_w.max()+1<262144
            assert prev_s.min()>=0 and prev_s.max()+1<8192
    print('layout',layout,'address pairs',32*4*8*128,'bit and index order exact, sectors 32 -> 16 / instruction')
