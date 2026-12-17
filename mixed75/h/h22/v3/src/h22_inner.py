"""Backward through last D2 SwiGLU and its two dynamic grouped convolutions."""
import torch as t
import math
DYN=8
INPUT=16
FIRST=32
DEEP=510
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

SCALE=64
ATTN=128
GATE=256
EARLY=SCALE|ATTN|GATE
def dynamic_grad(src,grad):
    a=src*grad
    b=t.zeros_like(a)
    b[:,1:]=src[:,:-1]*grad[:,1:]
    return t.stack((a,b),dim=2).reshape(*a.shape[:2],2,-1,16).sum(-1).flatten(2)
def earlier(gs,y,x,pre,co,res,attn,f,p,bits,step=16,turn=0,rounded=True):
    # Frozen normalized inputs and original pre/post coefficients are from the
    # actual forward. The matrix products below use the latest CPU master copy.
    out={}
    sel=slice(turn%min(len(x),step),None,step)
    x,y,pre,co=x[sel],y[sel],pre[sel],co[sel]
    gs=gs[sel]*(len(gs)/len(x))
    i,c=p.get('I',f.i),p.get('C',f.c)
    dy=grad_src(gs,co,c)
    if 'A' in p:
        a,b=p['A'],p['B']
        dy=dy+(dy@b.T)@a.T/math.sqrt(a.size(1))
        y=y+(y@a)@b/math.sqrt(a.size(1))
    z=taps(x,pre,i)
    if rounded and bits&GATE:
        inp=hf(hf(z.flatten(0,1))/32)
        rg,ru=hf(inp@f.gate.T)*32,hf(inp@f.up.T)*32
    else:rg,ru=swiglu(z,f,rounded)
    if bits&GATE:
        g=rg*p['G'][0]
        u=ru*p['G'][1]
        if rounded:g,u=bf(hf(g)),bf(hf(u))
    else:g,u=rg,ru
    sig=g.sigmoid()
    v=dy.flatten(0,1)@f.down
    dg=v*u*sig*(1+g*(1-sig))
    du=v*(bf(sig*g) if rounded else sig*g)
    if bits&GATE:
        out['G']=t.stack(((dg*rg).sum(0),(du*ru).sum(0)))
        dg,du=dg*p['G'][0],du*p['G'][1]
    if bits&(FIRST|INPUT|SCALE|ATTN):
        dz=(dg@f.gate+du@f.up).reshape_as(z)
        if bits&(INPUT|FIRST):
            base,mat=tap_grads(x,x,dz,bits&FIRST)
            if bits&INPUT:out['I']=base
            if bits&FIRST:out['J']=mat
        if bits&(SCALE|ATTN):
            dx=grad_src(dz,pre,i)
            dx+=dynamic_grad(x,dz)@p.get('J',f.j)
            dx+=dynamic_grad(y,gs)@p.get('D',f.d)
            r=res[sel]
            inv=t.rsqrt(r.square().mean(-1,keepdim=True)+1e-6)
            normalized=r*inv
            if bits&SCALE:out['N']=(normalized*dx).sum((0,1))
            if bits&ATTN:
                weighted=dx*p.get('N',f.n)
                dr=gs+(weighted-normalized*(normalized*weighted).mean(-1,keepdim=True))*inv
                out['T']=tap_grads(x,attn[sel],dr,False)[0]
    return out
