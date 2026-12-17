import os,sys,math,json
import numpy as np
import torch as t
from pathlib import Path
sys.path.insert(0,'src')
from h22_fit import *
def verify_grad():
    # Paired autograd using a residual addition, an anchor and a dynamic two-tap convolution.
    t.manual_seed(7)
    def x(*sizes):return t.randn(*sizes,dtype=t.float64)
    u=x(2,8,2048)
    a=(x(2048,8)/math.sqrt(2048)).requires_grad_()
    b=(x(8,2048)/200).requires_grad_()
    coef=x(2,8,2,128)/20
    base=(x(2,2048)/20).requires_grad_()
    y=u+u@a@b/math.sqrt(8)
    co=coef.repeat_interleave(16,-1)+base
    s=x(*u.shape)+y*co[:,:,0]
    s=t.cat([s[:,:1],s[:,1:]+y[:,:-1]*co[:,1:,1]],dim=1)
    w=x(2048);g=x(*u.shape);g[:,0]=0
    h=s*t.rsqrt(s.square().mean(-1,keepdim=True)+1e-6)*w
    (h*g).sum().backward()
    check=backblock(u,a.detach(),b.detach(),coef,base.detach(),backnorm(s.detach(),w,g),7)
    for k,m in zip('ABC',[a,b,base]):
        print('grad',k,(check[k]-m.grad).abs().max().item())
        t.testing.assert_close(check[k],m.grad,atol=2e-12,rtol=1e-10)
    for k,m in zip('ABC',[a,b,base]):
        index=(5,3) if k!='C' else (1,9)
        def loss(e):
            with t.no_grad():
                m[index]+=e
                y=u+u@a@b/math.sqrt(8)
                c=coef.repeat_interleave(16,-1)+base
                z=x0+c[:,:,0]*y
                z[:,1:]+=c[:,1:,1]*y[:,:-1]
                v=(z*t.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)*w*g).sum()
                m[index]-=e
                return float(v)
        with t.no_grad():
            x0=s.detach()-co[:,:,0]*y
            x0[:,1:]-=co[:,1:,1]*y[:,:-1]
        grad=(loss(1e-5)-loss(-1e-5))/2e-5
        assert abs(grad-check[k][index].item())<2e-7
    print('gradient verified')
def synthetic(f):
    n=PACK
    rng=np.random.default_rng(72)
    r=np.zeros(n,dtype=ROW)
    r['stamp']=2207
    r['n']=np.arange(n)%8+1
    r['anchor']=100
    r['path']=np.arange(8)
    r['ids']=rng.integers(0,V,(n,7,16))
    r['gold'][:,:7]=r['ids'][:,:,1]
    r['gold'][::3,0]=526
    r['y']=rng.standard_normal((n,8,DIM))/256
    r['coef']=rng.standard_normal((n,8,2,128))/50
    r['state']=rng.standard_normal((n,8,DIM))
    s=as_cpu(r['state'][:,1:])
    r['h']=(s*t.rsqrt(s.square().mean(-1,keepdim=True)+1.e-6)*f.norm).numpy()
    r['teacher']=rng.standard_normal((n,8,DIM))
    return r
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    verify_grad()
    print(ROW.itemsize,[(k,v[1]) for k,v in ROW.fields.items()])
    f=Frozen()
    data=synthetic(f)
    print('pretrained scale',f.p.std(),f.c.std(),f.norm.std())
    for arm in [1,2,4,6,7]:
        fit=Learner(f,arm)
        baseline=fit.wire()
        for i in range(6):fit.fit(data)
        assert not t.equal(fit.wire(),baseline)
        other=Learner(f,arm,initial=fit.state())
        assert t.equal(other.wire(),fit.wire())
        altered=data.copy()
        for i,n in enumerate(data['n']):
            altered['h'][i,int(n):]=np.nan
            altered['teacher'][i,int(n):]=np.nan
        other.fit(altered);fit.fit(data)
        assert t.equal(other.wire(),fit.wire())
        print(arm,fit.info())
    for k in ('P','C','A','B'):
        z=fit.state()
        z[k][0,0,0]=np.inf
        try:Learner(f,7,initial=z);raise AssertionError
        except ValueError:pass
    print('fit OK')
