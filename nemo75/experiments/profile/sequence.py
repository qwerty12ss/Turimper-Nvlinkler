"""A sequence of alternating new and exact-hit prompts without resetting expert contents."""
import ctypes as C
from doc_report import candidates,split_counts,decide,state
from pathlib import Path
import numpy as np
import json
lib=C.CDLL(str(state/'sequence.so'))
lib.simulate.restype=None
a=np.load(state/'prefill_cal.npz')
test=np.load(state/'policy_eval.npz')
base=a['prior'].astype('i')
cal=candidates(a,8)
freq=np.mean(a['counts'][a['family']<4]>0,axis=(0,1))
cases=[]
for i in range(8):
    prefix=test['in'+str(i)]
    full=np.stack([np.bincount(layer.ravel(),minlength=512) for layer in prefix])
    short=np.stack([np.bincount(layer[:1024].ravel(),minlength=512) for layer in prefix])
    calls=test['out'+str(i)]
    assert calls.dtype==np.uint8
    cases.append((full,short,np.ascontiguousarray(calls)))
cap=split_counts(base,328).astype('i')

def sequence(bonus,boost,weight):
    policy=base+np.rint(freq*bonus).astype('i')
    hot=decide(cal,cap).astype('i')
    totals=[]
    for full,short,calls in cases*2:
        pre=decide(np.where(hot,1e9,cal),cap+(512-cap)//5)
        row=[int(((p>0)&~pre).sum()+(pre&~hot.astype(bool)).sum()) for p in (full,short)]
        for source in (full,0):
            scores=(policy+source*weight).astype('i')
            w,n,_=calls.shape
            out=np.empty((w,n),dtype='i')
            assert hot.flags.c_contiguous
            lib.simulate(w,n,boost,*[C.c_void_p(x.ctypes.data) for x in (hot,scores,calls,cap)],0,1,C.c_void_p(out.ctypes.data))
            assert out[0,0]>=0
            row+= [int(out.sum()),int(np.maximum(0,out-1).sum())]
        totals.append(row)
    u=np.array(totals)[8:].mean(0)
    return dict(bonus=bonus,boost=boost,weight=weight,average=u.round(2).tolist(),seq=totals)

rows=[sequence(b,g,w) for b in (0,32,64,96,128,192,256,384,512,768,1024,1536,2048) for g in (128,256,512) for w in (8192/3840,0)]
Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2))
for r in rows:
    if r['weight'] and r['boost']==128:print(r['bonus'],*[round(x) for x in r['average']])
