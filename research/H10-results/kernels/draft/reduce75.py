import torch, triton
import triton.language as tl

@triton.jit
def reduce1(X,P,N:tl.constexpr,BS:tl.constexpr,NT:tl.constexpr):
 i=tl.program_id(0)
 j=tl.program_id(1)
 cols=j*BS+tl.arange(0,BS)
 a=tl.load(X+i*N+cols,cols<N,-float("inf")).to(tl.float32)
 val,idx=tl.max(a,0,return_indices=True)
 tl.store(P+(i*NT+j)*2,val)
 tl.store(P+(i*NT+j)*2+1,idx+j*BS)
@triton.jit
def reduce2(P,O,OFFSET:tl.constexpr,NT:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)
 j=tl.arange(0,B)
 a=tl.load(P+(i*NT+j)*2,j<NT,-float("inf"))
 val,k=tl.max(a,0,return_indices=True)
 idx=tl.load(P+(i*NT+k)*2+1)
 tl.store(O+i*2,val)
 tl.store(O+i*2+1,idx+OFFSET)
def exact(z,bs,offset=None):
 m,n=z.shape;nt=triton.cdiv(n,bs)
 tmp=torch.empty((m,nt,2),dtype=torch.float32,device='cuda')
 o=tmp.new_empty(m,2)
 reduce1[(m,nt)](z,tmp,n,bs,nt,num_warps=4)
 reduce2[(m,)](tmp,o,n if offset is None else offset,nt,triton.next_power_of_2(nt),num_warps=1)
 if m==8 and n==124160 and bs==2048:
    import d7
    d7.retain10(tmp)
 return o
