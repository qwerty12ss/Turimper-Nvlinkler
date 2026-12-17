"""CPU-only CTA index and ctypes arity check. Does not load any CUDA binary."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import runpy
from types import SimpleNamespace
from unittest.mock import patch
import torch,numpy as np
from gen_gate16 import variants
assert not torch.cuda.is_initialized()
spec=list(variants())
assert len(spec)==len({v[0] for v in spec})==48
for flip in (0,1):
    for warps in (1,2,4,8):
        seen=np.zeros((8,8,256),dtype='i4')
        for block in range(32 if flip else 16):
            for y in range(8//warps):
                for t in range(32*warps):
                    lane=t&31;split=y*warps+(t>>5);group=lane//4;pair=lane%4
                    c=block*(8 if flip else 16)+group
                    if flip:seen[split,group,block*8+2*pair:block*8+2*pair+2]+=1
                    else:
                        seen[split,2*pair:2*pair+2,c]+=1
                        seen[split,2*pair:2*pair+2,c+8]+=1
                    assert 0<=split*128+pair and split*128+pair+31*4<1024
        assert (seen==1).all()
q=runpy.run_path('gate16.py')
env=q['project'].__globals__
calls=[]
def stub(name,n):
    def f(*a):
        assert len(a)==n and a[-1]==42
        calls.append((name,a))
        return 0
    return f
env.update(call=stub('gate',6),select=stub('top',15),api=SimpleNamespace(call=stub('keep',17),fill=stub('fill',2)))
rank=SimpleNamespace(r=0,s=SimpleNamespace(cuda_stream=42),w=[torch.zeros((256,2048),dtype=torch.float16)]*40,
             p=torch.zeros((8,8,256),dtype=torch.float16),fmt=torch.zeros((40,256),dtype=torch.int32),
             meta=torch.zeros((40,2048),dtype=torch.int32))
src=torch.zeros((8,2048),dtype=torch.float16)
start=torch.zeros_like(rank.meta)
y=dict(words=torch.zeros((40,q['OUT']),dtype=torch.int32),logits=torch.zeros((40,8,256),dtype=torch.float16),live=[None]*40)
y['args']=q['pointers'](rank,y)
with patch.object(torch.nn.functional,'linear',lambda x,w:torch.zeros((8,256),dtype=torch.float16)):
    for mode in (0,1,4):
        env['keep']=mode
        for v in q['ALL']:
            for op in ('projection','route'):
                calls.clear()
                q['project']((rank,src,start),y,42,v,op)
                assert sum(n=='gate' for n,_ in calls)==(40 if v.code else 0)
                if op=='route':
                    assert sum(n=='top' for n,_ in calls)==(2 if mode else 40)
                    assert sum(n=='keep' for n,_ in calls)==(38 if mode else 0)
                    assert sum(n=='fill' for n,_ in calls)==(38 if mode==1 else 0)
                for name,args in calls:
                    if name=='gate':
                        assert bool(args[3])==(v.warps<8)
                        assert args[4]==v.code and args[0]==src.data_ptr()
assert not torch.cuda.is_initialized()
print('48 SM75 gate shapes, 8 exact output coverages and 294 deployment schedules valid')
