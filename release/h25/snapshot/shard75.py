import triton, triton.language as tl
@triton.jit
def _local_scores(Q,Keys,Positions,Tree,Logits,
                  QR:tl.constexpr,QH:tl.constexpr,ROW:tl.constexpr,PAGE:tl.constexpr,RANK:tl.constexpr):
    node=tl.arange(0,16)
    d=tl.arange(0,128)
    heads=tl.arange(0,32)
    key=tl.load(Keys+node[:,None]*128+d[None,:],mask=node[:,None]<8,other=0.)
    query=tl.load(Q+(heads[None,:]//4)*QR+(heads[None,:]%4)*QH+d[:,None])
    product=tl.dot(key,query,out_dtype=tl.float32)
    dot=tl.sum(tl.reshape(tl.maximum(product,0.),(16,8,4)),axis=2)
    base=tl.load(Positions)
    rows=tl.arange(0,8)
    depth=tl.load(Tree+rows*16+9)
    for k in tl.static_range(2):
        col=base//4+k
        end=col*4+3-base
        ancestor=tl.load(Tree+rows*16+end,mask=end<=depth,other=-1)
        score=tl.sum(tl.where(node[:,None]==ancestor[None,:],dot,0.),axis=0)
        if PAGE>0:
            localcol=col//(PAGE*2)*PAGE+col%PAGE
            tl.store(Logits+rows*ROW+localcol,score,mask=(end<=depth)&((col//PAGE)%2==RANK))
        else:
            tl.store(Logits+rows*ROW+col,score,mask=end<=depth)


import ctypes as C
from pathlib import Path
import torch
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(Path(__file__).with_name('shard.so')))
lib.run_page.argtypes=[P]*5+[I]*8+[P]
lib.selectShard.argtypes=[P]*4+[I]*3+[P]
lib.mergeShard.argtypes=[P]*3
def half(q,k,t,v,z,page,r,keys,pos,tree):
    assert q.shape==(8,4,128) and k.shape[1]==page and q.stride(0)==4*q.stride(1)
    assert q.dtype==k.dtype==torch.float16 and v.dtype==t.dtype==torch.int32
    assert k.stride(1)==128 and q.stride(-1)==k.stride(-1)==t.stride(-1)==v.stride(-1)==1 and z.is_contiguous()
    assert z.shape[1]%page==0 and page%16==0
    assert not lib.run_page(q.data_ptr(),k.data_ptr(),t.data_ptr(),v.data_ptr(),z.data_ptr(),z.stride(0),q.stride(0),q.stride(1),k.stride(0),page,1,0,r,torch.cuda.current_stream().cuda_stream)
    _local_scores[(1,)](q,keys,pos,tree,z,q.stride(0),q.stride(1),z.stride(0),page,r,num_warps=1)
def pack(z,v,k,w,r,p):
    assert k.shape==(8,512) and k.is_contiguous() and k.dtype==torch.int64 and w.nbytes>=524416
    assert not lib.selectShard(z.data_ptr(),v.data_ptr(),k.data_ptr(),w.data_ptr(),z.stride(0),r,p,torch.cuda.current_stream().cuda_stream)
def merge(t,o):
    assert t.shape==(16,512) and t.dtype==torch.int64 and t.is_contiguous() and o.shape==(8,512) and o.is_contiguous() and o.dtype==torch.int32
    assert not lib.mergeShard(t.data_ptr(),o.data_ptr(),torch.cuda.current_stream().cuda_stream)
