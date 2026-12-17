"""Experimental, single K7 only. Arithmetic follows gdn_conv.py (vLLM/FLA)."""
from vllm.triton_utils import triton,tl
from gdn_conv import hist_update,conv_elem

@triton.jit
def combined(state,x,history,weight,tree,A,bias,a,b,indices,prev,terms,offsets,ho,
             SR:tl.constexpr,SA:tl.constexpr,SB:tl.constexpr,CS:tl.constexpr,SX:tl.constexpr,
             scale,M:tl.constexpr):
    tile=tl.program_id(0)
    j=tl.arange(0,128)
    if tile==32:
        u=tl.load(a+(j//16)*SA+j%16).to(tl.float32)+tl.load(bias+j%16).to(tl.float32)
        soft=tl.where(u<=20.,tl.log(1.+tl.exp(u)),u)
        g=-tl.exp(tl.load(A+j%16).to(tl.float32))*soft
        y=tl.load(b+(j//16)*SB+j%16).to(tl.float32)
        tl.store(terms+j*260+256,tl.exp(g))
        tl.store(terms+j*260+257,tl.sigmoid(y))
        prior=tl.load(prev).to(tl.int32)-1
        i=tl.where(j==8,prior,j)
        ids=tl.load(indices+i,mask=(i>=0)&(i<8),other=0).to(tl.int64)
        tl.store(offsets+j,tl.where(tl.load(indices)>0,ids*SR,0),mask=j<9)
    else:
        hist_update(state,x,history,prev,indices,CS,1,4096,SX,ho)
        tl.debug_barrier()
        for h in tl.static_range(8//M):
            if M==1:
                t=tile*0+h
                jj=j
            else:
                t=h*M+tl.arange(0,M)[:,None]
                jj=j[None,:]+0*t
            row=tree+t*16
            t0=tl.load(row+10)
            t1=tl.load(row+11)
            t2=tl.load(row+12)
            val=conv_elem(history,weight,tile*128+jj,t0,t1,t2,t)
            if tile<16:
                if M==1:
                    val=val*tl.rsqrt(tl.sum(val*val)+1e-6)
                else:
                    val=val*tl.rsqrt(tl.sum(val*val,axis=1,keep_dims=True)+1e-6)
                if tile<8:
                    val=val*scale
                slot=(tile%8)*2+tl.where(tile<8,1,0)
                tl.store(terms+(t*16+slot)*260+jj,val)
            else:
                tl.store(terms+(t*16+tile-16)*260+128+jj,val)

@triton.jit
def histwide(state,x,hist,tokens,indices,SR:tl.constexpr,SX:tl.constexpr,offsets,N:tl.constexpr):
    r=tl.program_id(0)*N+tl.arange(0,N)
    idx=tl.load(indices)
    previous=tl.load(tokens)
    if (idx<=0)|(previous<1)|(previous>8):
        if tl.program_id(0)==0:
            tl.store(offsets+r,-1,mask=r<8)
        return
    if tl.program_id(0)==0:
        tl.store(offsets+r,idx.to(tl.int64)*SR+(r+2)*4096,mask=r<8)
    row=idx.to(tl.int64)*SR+r
    offset=(previous-1)*4096
    a=tl.load(state+row+offset)
    b=tl.load(state+row+offset+4096)
    c=tl.load(state+row+offset+8192)
    tl.debug_barrier()
    tl.store(hist+r,a)
    tl.store(hist+4096+r,b)
    tl.store(hist+8192+r,c)
    tl.store(state+row,b)
    tl.store(state+row+4096,c)
    for i in tl.static_range(8):
        v=tl.load(x+SX*i+r)
        tl.store(state+row+(2+i)*4096,v)
        tl.store(hist+(3+i)*4096+r,v)
