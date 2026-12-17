"""Differentiate the exact surrogate end-to-end before measuring packed, rounded replay."""
import os,sys,time,csv
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(Path(__file__).parent/'src'))
from h22_fit import *
from h22_inner import *
from types import SimpleNamespace as NS
def reference():
    torch.manual_seed(9)
    def val(*shape):return t.randn(shape,dtype=t.float64)*.1
    B,M,K,H=3,32,8,48
    x=val(B,K,M)
    f=NS(gate=val(H,M),up=val(H,M),down=val(M,H))
    i,c=val(2,M),val(2,M)
    j,d=val(M//8,M),val(M//8,M)
    a,b=val(M,4),val(4,M)
    for value in (i,d,j):value.requires_grad_()
    pre=(x@j.T).reshape(B,K,2,-1)
    co=(x@d.T).reshape(B,K,2,-1)
    z=taps(x,pre,i)
    g,u=swiglu(z,f,False)
    y=((u*t.nn.functional.silu(g))@f.down.T).view(B,K,M)
    yh=y+(y@a)@b/2
    state=taps(yh,co,c)
    gs=val(*state.shape)
    ref=t.autograd.grad((state*gs).sum(),[i,j,d])
    with t.no_grad():
        out=internal(gs,y,x,pre,co,i,c,f,63,a,b,1,0,False)
        for k,r in zip(('I','J','D'),ref):
            t.testing.assert_close(out[k],r,rtol=2e-10,atol=1e-12)
            print(k,(out[k]-r).abs().max().item())
def speed():
    t.manual_seed(7)
    f=Frozen();f.need_mlp()
    x=t.randn(PACK,8,DIM)*.04
    pre=(x@f.j.T).view(PACK,8,2,128)
    co=(x@f.d.T).view(PACK,8,2,128)
    y=t.randn_like(x);gs=t.randn_like(x)*1e-5
    rows=[]
    for bits,step in [(8,1),(16,32),(16,16),(16,8),(16,4),(32,16),(56,16),(56,8)]:
        m=Learner(f,bits)
        times=[]
        for it in range(7):
            begin=time.perf_counter()
            grads=internal(gs,y,x,pre,co,f.i,f.c,f,bits,step=step,turn=it)
            m.step(grads)
            m.wire()
            times.append((time.perf_counter()-begin)*1000)
        row=dict(bits=bits,every=step,median=np.median(times[1:]),p95=np.percentile(times[1:],95),max=max(times),changed=sum(m.info()['modified'].values()))
        rows.append(row);print(row,flush=True)
    with open('data/inner-cost.csv','w') as fout:
        w=csv.DictWriter(fout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    reference()
    speed()
