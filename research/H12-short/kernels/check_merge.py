from collections import Counter
import itertools
from gen_merge import variants
for lay in range(5):
    rows=[]
    joined={}
    # Simulate one n64 pair, all 256 threads and four K contributions.
    for q,t in itertools.product(range(4),range(256)):
        part=t>>6
        lane=t&31
        side=(t>>5)&1
        cols=(q*16+lane//4+256*side,q*16+lane//4+256*side+8)
        row=2*(lane%4)
        if lay%2==0:
            pack=[(part,row+z,col) for z in range(2) for col in cols]
        else:
            pack=[(part,row+z,col) for col in cols for z in range(2)]
        if lay in (2,3):
            old=joined.setdefault((part,q,lane),[None]*4)
            old[2*side:2*side+2]=pack[:2]
            old=joined.setdefault((part,q,lane+32),[None]*4)
            old[2*side:2*side+2]=pack[2:]
        else:
            assert (part,q,t%64) not in joined
            joined[part,q,t%64]=pack
    assert len(joined)==4*4*64
    for t in range(256):
        part=t>>6
        lane=t&31
        side=(t>>5)&1
        if lay==4 and side:continue
        row=2*(lane%4)
        base=part*16+lane//4
        for q in range(4):
            if lay<2:
                p=joined[q,part,lane][side*2:side*2+2]+joined[q,part,lane+32][side*2:side*2+2]
            elif lay<4:
                p=joined[q,part,t%64]
            else:
                p=joined[q,part,lane]+joined[q,part,lane+32]
            if lay%2==0:
                rowset=[side] if lay!=4 else [0,1]
                target=[(q,row+z,base+8*h) for z in rowset for h in range(2)]
            else:
                target=[(q,row+z,base+8*side) for z in range(2)]
            assert p==target+[(a,b,c+256) for a,b,c in target]
            if q==3:rows.extend((r,c) for q,r,c in target)
    assert Counter(rows)==Counter(itertools.product(range(8),range(64)))
    print('Layout',lay,len(rows),'positions, 4 parts, gate and up agree')
assert len(list(variants()))==40
print('OK')
