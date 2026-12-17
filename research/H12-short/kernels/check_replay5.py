"""CPU ABI/scheduling smoke test. Never imports the CUDA binaries or creates a GPU context."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import runpy
from types import SimpleNamespace
from unittest.mock import patch
import torch
import numpy as np
import replay5 as Q
import cache_cpu as C
assert not torch.cuda.is_initialized()
def new_raw(n):return torch.zeros(n,dtype=torch.int32)
def f16(n):return torch.full(n,float('nan'),dtype=torch.float16)
Q.B.new_raw=new_raw
Q.f16=f16
calls=[]
def stub(name,n):
    def call(*args):
        assert len(args)==n,(name,len(args))
        assert args[-1]==123
        calls.append((name,args))
        return 0
    return call
api=SimpleNamespace(ref=stub('native',4),fill=stub('fill',2),call=stub('keep',17))
Q.api=api
Q.selection=stub('opt',15)
Q.dispatch13={k:stub('W13',15) for k in ('original','pairmix','words','stripes','stride13')}
Q.dispatch2={k:stub('W2',15) for k in ('original','pairmix','words')}
Q.baseline=Q.Step(grouped=41610)
keep=runpy.run_path('keep8.py')
keep['run'].__globals__.update(api=api,select=Q.selection)
with patch.object(torch.Tensor,'cuda',lambda t:t):
    fake=SimpleNamespace(meta=new_raw((40,2048)),r=0,fmt=torch.from_numpy(C.FMTS),
                           inputs={i:[(i*100+a)*16 for a in range(16)] for i in Q.ACTIVE})
    x=torch.zeros((40,8,256),dtype=torch.float16)
    y=Q.outputs()
    for trace in (False,True):
        y['trace' if trace else 'plain']=Q.addresses(fake,x,y,trace)
    bx=new_raw((40,2048))
    for mode in (0,1,2,3,8):
        Q.keep=mode
        for trace in (False,True):
            for v in (Q.variants1()[0],Q.variants1()[3],Q.variants1()[-1],Q.Step(merged=500004,grouped=41610)):
                calls.clear()
                Q.replay((fake.meta,bx),y,123,v,'full',trace)
                per=4 if mode<=2 else 3
                assert len(calls)==38*per
                for i in range(38):
                    a=calls[per*i:per*(i+1)]
                    assert [q[0] for q in a]==(['opt','native'] if mode==0 else ['keep','fill'] if mode<=2 else ['keep'])+['W13','W2']
                    b=a[0][1];m=a[1][1][2] if mode==0 else b[14]
                    assert bool(b[8])==trace and b[12]==C.DEFAULT[i+1]
                    up,down=a[-2][1],a[-1][1]
                    assert up[:4]==down[:4]==(b[9],b[10],m,0)
                    assert up[10]==down[4]==y['act'][i].data_ptr()
                    assert down[10]==b[1] and down[11]==y['sum'][i].data_ptr()
                    assert bool(down[12])==trace and bool(up[11])==trace
                    assert (up[-2],down[-2])==(v.merged,v.grouped)
        z=SimpleNamespace(side=[SimpleNamespace(meta=fake.meta,base=0)])
        xx=keep['X'](z,np.zeros((2,40,8,256),dtype='f2'),C.seed())
        yy=xx.output(0)
        calls.clear()
        keep['run'](xx,yy,123,keep['Mode'](mode))
        assert len(calls)==76*(2 if mode<=2 else 1)
    for p in (1,2):
        a=torch.arange(64*256,dtype=torch.int32).reshape(64,256)
        x=a.view(64,16//p,p,2,4,2).permute(0,1,4,2,3,5).contiguous().view_as(a)
        assert torch.equal(Q.unpack(x,Q.Step(merged=110000+p)),a)
        Q.C.launch=lambda *a,**kw:None
        for code in ((110001,330014,550004) if p==1 else (110002,)):
            y={'act':x.clone()}
            Q.static_case(None,y,123,Q.Step(merged=code),'full',True)
            assert torch.equal(y['act'],a)
            y={'act':x.clone()}
            Q.static_case(None,y,123,Q.Step(merged=code),'full',False)
            assert torch.equal(y['act'],x)
assert not torch.cuda.is_initialized()
print('CPU adapter checks passed, 40 complete 38-layer launch schedules, 5 routing schedules, 2 inverse layouts')
