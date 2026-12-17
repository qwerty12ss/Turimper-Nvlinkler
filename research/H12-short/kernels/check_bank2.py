"""CPU-only shared-bank and global output checks of a full 8-by-2048 result."""
import numpy as np
from gen_bank2 import variants,make,settings
from gen_words import variants as words
from pathlib import Path
assert len(list(variants()))==24
for key in [111182]+[k+20000 for k,*_ in words(2)]:
    s=make(key)
    assert 'bank2_control(){return '+str(key)+';}' in s
    assert s.count('  PICK(')==24 and '__launch_bounds__(512,2) bank2(' in s

def index(form,r,g,component):
    pair=r>>4
    if form==0:return (r&15)*64+pair*8+g+component*32
    if form==1:return (r&15)*32+(g>>2)*16+pair*4+(g&3)
    return (r&15)*32+pair*8+g

def check(form,addr):
    if form==1:
        banks=(addr*2).reshape(-1,16)%32
        assert np.all(np.sort(banks,axis=1)==np.arange(0,32,2))
    else:
        assert np.all(np.sort(addr.reshape(-1,32)%32,axis=1)==np.arange(32))
write=read=coverage=0
for code,form,order,prob in variants():
    twice=form in (1,2)
    readers=64 if twice else 128
    # All choices of simultaneous slots participating in one warp store.
    slot=np.arange(4096,dtype='i4')[:,None]
    lane=np.arange(32,dtype='i4')[None,:]
    for z in range(2):
        assigned=(2*(lane&3)+z)*8+((slot>>(3*(lane&3)))&7)
        for side in range(2 if form==0 else 1):
            addresses=index(form,assigned,lane>>2,side)
            check(form,addresses)
            write+=len(addresses)
    # Independently validate logical float-pair ownership.
    lut={}
    for dst in range(64):
        for lane in range(32):
            if (lane&3)!=(dst>>4):continue
            g=lane>>2
            for side in range(2):
                at=index(form,dst,g,side)
                assert at<(1024 if form==0 else 512)
                k=at,side if form else 0
                assert k not in lut
                lut[k]=dst,16*(g%4)+g//4+side*8
    assert len(lut)==1024
    t=np.arange(readers,dtype='i4')
    row=2*((t>>(2 if form==1 else 3))&3)+((t>>5)&1)
    x=(((t>>4)&1)*4+(t&3)) if form==1 else t&7
    g=(((x&4)|((x&1)<<1)|((x>>1)&1)) if form==1 else (((x&1)<<2)|(x>>1))) if order else x
    for j in range(8):
        slot=row*8+j
        a=index(form,slot,g,t>>6)
        check(form,a)
        read+=len(a)//32
        for lane in t:
            for comp in ([0,1] if twice else [lane>>6]):
                location=a[lane],comp if form else 0
                assert lut[location]==(slot[lane],16*(g[lane]&3)+(g[lane]>>2)+comp*8)
    seen=np.zeros((8,2048),dtype='i4')
    for block in range(128):
        base=(block//4)*64+(block%4)*2+16*(g&3)+(g>>2)
        np.add.at(seen,(row,base+(t>>6)*8),1)
        if twice:np.add.at(seen,(row,base+8),1)
    assert (seen==1).all()
    coverage+=seen.size
print('CPU address coverage',coverage,'outputs, bank mappings for',write,'warp stores,',read,'warp reads')
