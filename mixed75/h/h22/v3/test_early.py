"""Differentiate the attention output residual and every tap including the anchor."""
import sys,os,time,csv
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(Path(__file__).parent/'src'))
from h22_fit import *
from h22_inner import *
from types import SimpleNamespace as NS
def reference():
    t.manual_seed(7)
    def val(*shape):return t.randn(shape,dtype=t.float64)*.21
    B,M,K,H=3,32,8,48
    attn=val(B,K,M)
    f=NS(gate=val(H,M),up=val(H,M),down=val(M,H),c=val(2,M),i=val(2,M),n=val(M),j=val(M//8,M),d=val(M//8,M))
    p={'T':val(2,M),'N':1+val(M),'G':1+val(2,H),'I':val(2,M),'J':val(M//8,M),'C':val(2,M),'D':val(M//8,M),'A':val(M,4),'B':val(4,M)}
    for v in p.values():v.requires_grad_()
    r=val(B,K,M)+taps(attn,val(B,K,2,M//16),p['T'])
    x=r*t.rsqrt(r.square().mean(-1,keepdim=True)+1e-6)*p['N']
    pre=(x@p['J'].T).view(B,K,2,-1)
    co=(x@p['D'].T).view(B,K,2,-1)
    z=taps(x,pre,p['I'])
    g,u=swiglu(z,f,False)
    y=((u*p['G'][1]*t.nn.functional.silu(g*p['G'][0]))@f.down.T).view(B,K,M)
    yh=y+(y@p['A'])@p['B']/2
    state=r+taps(yh,co,p['C'])
    gs=val(*state.shape)
    ref=dict(zip(p,t.autograd.grad((state*gs).sum(),list(p.values()))))
    with t.no_grad():
        out=earlier(gs,y,x,pre,co,r,attn,f,p,511,1,0,False)
        out.update(internal(gs,y,x,pre,co,p['I'],p['C'],f,DYN,p['A'],p['B'],1,0,False))
        for k,r in out.items():
            t.testing.assert_close(out[k],ref[k],rtol=1e-10,atol=1e-12)
            print(k,float((out[k]-ref[k]).abs().max()))
def speed():
    t.manual_seed(55)
    f=Frozen();f.need_mlp()
    x=t.randn(PACK,8,DIM)*.04;res=t.randn_like(x);attn=t.randn_like(x)
    pre=(x@f.j.T).view(PACK,8,2,128);co=(x@f.d.T).view(PACK,8,2,128)
    y=t.randn_like(x);gs=t.randn_like(x)*1e-5
    rows=[]
    for bits in (64,128,256,448,511):
        m=Learner(f,bits)
        times=[]
        for it in range(7):
            begin=time.perf_counter()
            grads=earlier(gs,y,x,pre,co,res,attn,f,m.p,bits,step=16,turn=it)
            m.step(grads)
            m.wire()
            times.append((time.perf_counter()-begin)*1000)
        row=dict(bits=bits,median=np.median(times[1:]),p95=np.percentile(times[1:],95),max=max(times))
        rows.append(row);print(row,flush=True)
    with open('data/early-cost.csv','w') as fout:
        w=csv.DictWriter(fout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':reference();speed()
