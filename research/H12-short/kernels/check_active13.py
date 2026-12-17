"""CPU mapping check. 40 variants, all active-row masks, and both stripe orientations."""
from gen_active13 import variants,make,settings
from gen_stripes import variants as stripes
from gen_words import variants as words
import numpy as np
from pathlib import Path
assert len(list(variants()))==40
for key in [110001]+[k+20000 for k,*_ in words(13)]+[k+50000 for k,*_ in stripes()]:
    s=make(key)
    assert 'active13_control(){return '+str(key)+';}' in s
    assert s.count('  PICK(')==40
    assert '__global__ void active13(' in s

def index(form,sw,q,side,r,a,g):
    if form<5:
        i=(q*64+side*32+g*4+r,q*64+side*32+r*8+g,r*64+side*32+q*8+g,
           r*64+q*16+side*8+g,side*128+q*32+r*8+g)[form]
        return i*2+(a^(q&sw))
    return (r*128+a*64+side*32+q*8+g,q*128+r*32+a*16+side*8+g,
            side*256+r*64+a*32+q*8+g)[form-5]

def transpose(l,g,q):
    if l is None:return g,q
    bank=g//4 if l&2 else g&1
    lower=(g&3 if l&2 else g//2)*(2 if l&1 else 1)
    return lower+(q//2)*(1 if l&1 else 4),2*bank+(q&1)

count=0
masks=np.arange(256,dtype='i4')[:,None]
for key,form,reader,sparse,swap in variants():
    for layout,shared in [(None,False)]+[(s,b) for s in range(4) for b in (True,False)]:
        t,q,a=(v.ravel() for v in np.indices((256,4,2)))
        group=t%32//4;pair=t%4;wp=t//64;side=t%64//32
        row=2*pair+a
        g0,q0=transpose(layout,group,q)
        i,j=(g0,q0) if shared else (group,q)
        store_id=wp*512+index(form,swap,j,side,pair,a,i)
        assert np.array_equal(np.sort(store_id),np.arange(2048))
        demanded=((masks>>row)&1)>0
        if not sparse:store=np.ones_like(demanded)
        elif form<5:store=((masks>>(row&~1))&3)>0
        else:store=demanded
        # Every active float2 maps to a unique destination before the block barrier.
        active=np.empty_like(store);active[:,store_id]=store
        t,z,s=(v.ravel() for v in np.indices((256,4,2)))
        segment=(t%32)//8 if reader else t//64
        gr=t%8 if reader else (t%32)//4
        rp=t//64 if reader else t%4
        half=t%64//32
        r=2*rp+half
        fetch=z*512+index(form,swap,segment,s,rp,half,gr)
        assert np.array_equal(np.sort(fetch),np.arange(2048))
        assert np.all(((masks>>r)&1)<=active[:,fetch])
        src=np.argsort(store_id)[fetch]
        assert np.array_equal(wp[src],z) and np.array_equal(side[src],s)
        assert np.array_equal(row[src],r)
        col=16*q0[src]+g0[src]
        u,v=(gr,segment) if shared else transpose(layout,gr,segment)
        assert np.array_equal(col,16*v+u)
        count+=len(masks)*len(fetch)
print('CPU verified',count,'read predicates, matrix, row, gate/up, K-order and sector orientation')
