"""CPU-only exercise of graph verification ordering, negative bit checks and candidate labels."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from unittest.mock import patch
from contextlib import nullcontext
from types import SimpleNamespace
import torch
import runpy
A=SimpleNamespace(**runpy.run_path("active13.py"))
Q=A.Q
assert not torch.cuda.is_initialized()
Q.baseline=Q.Step(merged=110001,grouped=111182)
Q.classify=A.classify;Q.packed=A.packed
vs=A.candidates(Q.baseline)
assert len(vs)==41 and sum(Q.packed(v.merged) for v in vs)==41
out=lambda:{'sum':torch.zeros((2,2),dtype=torch.float16),'rows':torch.zeros((2,672),dtype=torch.int32),
           'act':torch.zeros(2,dtype=torch.float16)}
def replay(x,y,stt,v,part,trace=False):
    y['act'].fill_(1)
    y['sum'].fill_(1)
    y['rows'][:,Q.STATS]+=1
    if broken and v==vs[-1]:y['act'].view(torch.int16)[0]-=1
def single(rank,case,variants,checks):
    ref=out();alt=out()
    ref['act'].fill_(1);ref['sum'].fill_(1)
    checks.extend(dict(variant=v.name,gpu=rank.r+3) for v in variants)
    return 0,ref,alt
def capture(stream,fn,inner):
    for _ in range(inner):fn()
    return SimpleNamespace(replay=fn)
def test(self,vs,part,*_):
    for r,s in enumerate(self.streams):
        for v in vs:
            y=self.out[r,v.name]
            Q.B.capture(s,lambda:Q.B.run(self.data[r],y,123,v,part),1)
    return [1]
Q.C.streams=['left','right']
ranks=[SimpleNamespace(r=i,s=s,meta=torch.zeros((40,2048),dtype=torch.int32)) for i,s in enumerate(Q.C.streams)]
with patch.object(torch.cuda,'device',lambda d:nullcontext()),patch.object(torch.cuda,'stream',lambda s:nullcontext()):
    with patch.object(Q.B.Pair,'test',test),patch.object(Q.B,'capture',capture):
        Q.replay=replay;Q.single=single
        checks=[]
        for broken in (False,True):
            try:A.trial(ranks,[dict(k=12800)],vs,checks,7,'screen')
            except RuntimeError as err:assert broken and 'bitdiff' in str(err)
            else:assert not broken and len(checks)==82 and all(x['graph_bitdiff']==0 for x in checks)
assert not torch.cuda.is_initialized()
print('82 captured mock graphs matched, a one-bit difference was detected')
