"""Accounting and round-trip of adaptive residual planes in actual MMA lane order."""
from data18 import *
import math
rows=[]
for name,lab in [('lm_head.weight','head'),('model.language_model.layers.12.linear_attn.in_proj_qkv.weight','qkv'),('model.language_model.layers.12.linear_attn.out_proj.weight','out'),('model.language_model.layers.3.self_attn.q_proj.weight','qsa_q')]:
 m=wt(name)
 for chunk in range(0,len(m),1024):
    a=(np.asarray(m[chunk:chunk+1024],dtype='u4')<<16).view('f').astype('f2')
    codes=(a*8).view('u2')
    assert not (codes&7).any() and np.isfinite(a).all()
    # contiguous K first, order of rows does not alter within-warp sector grouping
    tile=codes.reshape(-1,8,m.shape[1]//128,16,4,2).transpose(0,2,1,4,3,5).reshape(-1,32,32)
    sign=tile&32768;v=tile&32767
    lo=v.min(2);hi=v.max(2)
    base=np.minimum(lo>>7,127)<<7
    d=(v-base[:,:,None])>>3
    r=d&1023
    b1=(d.max(2)>=1024)
    b2=(d.max(2)>=2048)
    # A byte stores the base and b1. b2 is one uint32 bitmap per warp.
    mask1=np.packbits(((d>>10)&1).astype('u1'),axis=2,bitorder='little')
    mask2=np.packbits(((d>>11)&1).astype('u1'),axis=2,bitorder='little')
    assert not (mask1[~b1].any() or mask2[~b2].any())
    z=r.copy()
    for b,mask,shift in ((b1,mask1,10),(b2,mask2,11)):
        z[b]|=np.unpackbits(mask[b],axis=1,bitorder='little').astype('u2')<<shift
    rebuilt=sign|((z<<3)+base[:,:,None])
    assert np.array_equal(rebuilt,tile)
    assert np.array_equal((rebuilt.view('f2')*.125).view('u2'),a.view('u2').reshape(-1,8,m.shape[1]//128,16,4,2).transpose(0,2,1,4,3,5).reshape(-1,32,32))
    width=v.reshape(-1,8,128)
    old=1552*len(tile)+16*np.count_nonzero(width.max(2)-width.min(2)>16376)
    tail=4*(b1.sum(1)+b2.sum(1))
    main=1408+32+4+4
    rows.append(dict(group=lab,index=chunk,n=a.size,warps=len(tile),esc1=int(b1.sum()),esc2=int(b2.sum()),slow=int(np.count_nonzero(tail)),p12=int(old),ideal=int((main+tail).sum()),sector=int((main+((tail+31)//32)*32).sum()),max_tail=int(tail.max())))
 g=[r for r in rows if r['group']==lab]
 def total(c):return sum(r[c] for r in g)
 print(lab,'weights',total('n'),'b1',round(total('esc1')/total('warps')/32,4),'slow',round(total('slow')/total('warps'),5),'ideal ratio',round(total('ideal')/total('p12'),6),'sector ratio',round(total('sector')/total('p12'),6),flush=True)
 save('p11.csv',rows)
