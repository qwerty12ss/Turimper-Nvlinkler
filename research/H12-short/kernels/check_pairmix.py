from collections import Counter
import itertools
from gen_pairmix import variants
for L in (1,2):
    logical={}
    for col in range(256):
        route=(col>>1)&3; hi=(col>>3)&1;e=col&1
        dst=(col&~(L*16-1)) + route*(4*L) + ((col>>4)&(L-1))*4 + 2*hi + e
        assert dst not in logical
        logical[dst]=col
    assert set(logical)==set(range(256))
    addr=[]
    for j in range(0,16,L):
        for lane in range(4):
            offset=((j//L)*8*L+lane*2*L)*2
            assert offset%(4*L)==0
            for z,h,e in itertools.product(range(L),range(2),range(2)):
                loc=offset+z*4+h*2+e
                assert logical[loc]==(j+z)*16+h*8+lane*2+e
                addr.append(loc)
    assert sorted(addr)==list(range(256))
    print('L',L,'all 256 offsets valid, bijective and aligned')
print('candidate count',len(list(variants())))
