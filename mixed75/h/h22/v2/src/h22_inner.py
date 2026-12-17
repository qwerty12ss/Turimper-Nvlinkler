"""Backward through last D2 SwiGLU and its two dynamic grouped convolutions."""
import torch as t
import math
DYN=8
INPUT=16
FIRST=32
DEEP=62
def bf(x):return x.bfloat16().to(x.dtype)
def hf(x):return x.half().to(x.dtype)
def pack13(x):return bf(x).half()

def taps(x,coef,base):
    w=coef.repeat_interleave(16,-1)+base
    z=x*w[:,:,0]
    z[:,1:]+=x[:,:-1]*w[:,1:,1]
    return z
def tap_grads(x,src,g,dynamic=True):
    # x is output of the factor projection's parent RMSNorm.
    # src is the unfiltered MLP activation or unfiltered normalized input.
    u=src*g
    v=t.zeros_like(u)
    v[:,1:]=src[:,:-1]*g[:,1:]
    base=t.stack((u.sum((0,1)),v.sum((0,1))))
    if not dynamic:return base,None
    dq=t.stack((u,v),dim=2).reshape(*u.shape[:2],2,-1,16).sum(-1)
    return base,dq.flatten(2).flatten(0,1).T@x.flatten(0,1)
def grad_src(g,co,base):
    k=co.repeat_interleave(16,-1)+base
    z=g*k[:,:,0]
    z[:,:-1]+=g[:,1:]*k[:,1:,1]
    return z

def swiglu(z,f,rounded):
    z=z.flatten(0,1)
    if rounded:
        z=hf(hf(z)/32)
        g=bf(hf(z@f.gate.T)*32)
        u=bf(hf(z@f.up.T)*32)
    else:
        g=z@f.gate.T
        u=z@f.up.T
    return g,u

def hidden_grad(dy,z,f,rounded):
    g,u=swiglu(z,f,rounded)
    sig=g.sigmoid()
    a=g*sig
    v=dy.flatten(0,1)@f.down
    dg=v*u*sig*(1+g*(1-sig))
    du=v*(bf(a) if rounded else a)
    return (dg@f.gate+du@f.up).reshape_as(z)

def internal(gs,y,x,pre,co,base_i,base_c,f,bits,a=None,b=None,step=16,turn=0,rounded=True):
    if a is not None:
        y0=y
        y=y0+((y0@a)@b)/math.sqrt(a.size(1))
    out={}
    if bits&DYN:
        out['D']=tap_grads(x,y,gs)[1]
    if bits&(INPUT|FIRST):
        # At least one example per nonempty packet. Offset changes with Adam step.
        offset=turn%min(step,len(x))
        sel=slice(offset,None,step)
        dy=grad_src(gs[sel],co[sel],base_c)*(len(x)/len(x[sel]))
        if a is not None:
            dy=dy+(dy@b.T)@a.T/math.sqrt(a.size(1))
        xs=x[sel]
        z=taps(xs,pre[sel],base_i)
        dz=hidden_grad(dy,z,f,rounded)
        static,dynamic=tap_grads(xs,xs,dz,bits&FIRST)
        if bits&INPUT:out['I']=static
        if bits&FIRST:out['J']=dynamic
    return out
