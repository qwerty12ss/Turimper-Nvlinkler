from collections import Counter
import itertools
from gen_combine import variants
for key,f,w,wide,phase in variants():
    n,h=64//f,8//f
    assert n*8<=w*32
    for sub in range(f):
        locations=[]
        for lane in range(32):
            g=lane//4
            prev=sub*h + g//f
            st=(g%f)*(4//f)
            for i,z,j in itertools.product(range(4//f),range(2),range(2)):
                p=prev%h+(st+i)*2*h+h*j
                feature=sub*h+(p//h)*8+p%h
                assert feature==prev+(st+i)*16+8*j
                assert 0<=p<n and 0<=feature<64
                locations.append((2*(lane%4)+z,p))
        assert Counter(locations)==Counter(itertools.product(range(8),range(n)))
    for cnt in range(65):
        for index in range(32):
            off=((cnt*index)>>5) if phase else 0
            done=[]
            for warp in range(w):
                for q in range(warp,cnt,w):
                    idx=q+off
                    done.append(idx if idx<cnt else idx-cnt)
            assert sorted(done)==list(range(cnt))
print(len(list(variants())),'valid, all 65 counts and 32 phases, no holes or repeated writer')
