"""Identify the six-way FP16 split-reduction tree. CPU emits witness inputs.
The optional GPU comparison may only run through the TP2 gate."""
from functools import lru_cache
import numpy as np
from pathlib import Path
import os,json,subprocess
D=Path(__file__).parent
@lru_cache(None)
def trees(items):
    if len(items)==1:return (items[0],)
    out=[]
    for mask in range(1,1<<len(items),2):
        a,b=tuple(x for i,x in enumerate(items) if mask>>i&1),tuple(x for i,x in enumerate(items) if not (mask>>i&1))
        if not b:continue
        for l in trees(a):
            for r in trees(b):out.append((l,r))
    return tuple(out)
def evaluate(tree,values):
    if isinstance(tree,int):return values[:,tree].astype(np.float32)
    return evaluate(tree[0],values)+evaluate(tree[1],values)
def make():
    rng=np.random.default_rng(12875)
    x=np.arange(1024)
    special=np.ldexp(rng.integers(1,129,len(x)),rng.integers(-23,-14,len(x)))
    x1=np.exp2(rng.integers(7,12,len(x)))
    x2=np.exp2(rng.integers(-15,8,len(x)))
    x3=np.ldexp(rng.integers(1,129,len(x)),rng.integers(-24,-13,len(x)))
    rows=np.column_stack([x1,-x1,x2,-x2,special,-x3])
    rows=np.take_along_axis(rows,rng.random(rows.shape).argsort(axis=1),axis=1).astype(np.float16)
    return rows
def cpu(rows):
    t=trees(tuple(range(6)))
    bits=np.stack([evaluate(tr,rows).astype(np.float16).view(np.uint16) for tr in t])
    return t,bits
def run():
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch
    assert torch.cuda.device_count()==2
    rows=make()
    t,bits=cpu(rows)
    result=[]
    for r in [0,1]:
        torch.cuda.set_device(r)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        x=torch.ones((8,2048),dtype=torch.float16,device='cuda')
        scores=[]
        for i in [0,512]:
            a=torch.zeros((512,2048),device='cuda',dtype=torch.float16)
            a[:,::384]=torch.from_numpy(rows[i:i+512]).cuda()
            v=torch.nn.functional.linear(x,a)
            assert torch.equal(v[0].expand_as(v),v)
            scores.append(v[0].cpu().numpy().view(np.uint16))
        y=np.concatenate(scores)
        dist=(bits!=y[None,:]).sum(axis=1)
        candidates=np.flatnonzero(dist==0).tolist()
        report=dict(gpu=r+3,count=len(candidates),distance=int(dist.min()),trees=[t[i] for i in candidates])
        result.append(report)
        print(report,flush=True)
    (D/'splitproof.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    import sys
    if '--gpu' in sys.argv:run()
    else:
        t,b=cpu(make())
        print('trees',len(t),'unique signatures',len(np.unique(b,axis=0)))
