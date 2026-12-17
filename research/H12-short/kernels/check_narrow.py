"""Sanity check for the proposed warp layouts. No accelerator dependency."""
import itertools
from collections import Counter

def cover(F,kind):
    L=4//F
    old=[]
    for sub in range(F):
        gperm=lambda g: ((g//F,g%F) if kind==0 else (g%(8//F),g//(8//F)))
        for lane in range(32):
            g,p=divmod(lane,4)
            h,b=gperm(g)
            prev_g=sub*(8//F)+h
            prev_lane=prev_g*4+p
            idx=b*L
            for i in range(L):
                assert 0<=idx+i<4 and 0<=prev_g<8
                assert prev_lane%4==p
                old.append((sub,lane,i,prev_lane,idx+i))
    assert Counter((k,j) for _,_,_,k,j in old)==Counter(itertools.product(range(32),range(4)))
    store=[]
    for sub,lane,i,k,j in old:
        for z in range(2):
            for high in (0,8):
                out=(k//4)+16*j+high
                row=(lane%4)*2+z
                store.append((row,out))
    assert Counter(store)==Counter(itertools.product(range(8),range(64)))
    for nbyte in (8,4):
        for sub in range(F):
            addresses=[]
            for t,lane,i,k,j in old:
                if sub!=t:continue
                origin=(4*k+j)*nbyte
                addresses.extend(range(origin,origin+nbyte))
                if i==0:assert origin%(nbyte*L)==0
                g=lane//4
                k0,b=gperm(g)
                n= (sub*(8//F)+k0)*4+b*L+i
                assert n==(k//4)*4+j
                if nbyte==4:
                    # Each pair of NV coefficients shares a packed uint32 scale word.
                    x=((k//4)*2+j//2)*4+(j%2)
                    y=(n//2)*4+n%2
                    assert x==y
            sectors=Counter(i//32 for i in addresses)
            assert all(v==32 for v in sectors.values())
            assert len(addresses)==len(set(addresses))==32*nbyte*L
            assert len(sectors)==nbyte*L
            assert max(sectors)-min(sectors)+1==len(sectors)
for F in (2,4):
    for kind in (0,1):
        cover(F,kind)
        for tiles,warps in ((8,(1,2,4)),(32,(1,2,4,8))):
            for w in warps:
                for n in range(65):
                    blocks=tiles*F//w
                    assignments=[]
                    for index in range(64*blocks):
                        expert=index//blocks
                        if expert>=n:continue
                        for warp in range(w):
                            atom=(index%blocks)*w+warp
                            assignments.append((expert,atom//F,atom%F))
                    assert assignments==list(itertools.product(range(n),range(tiles),range(F)))
        print('N',64//F,'layout',kind,'valid')
print('OK')
