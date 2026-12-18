"""Estimate decode misses when migrating experts already fetched by prompt DMA."""
from pathlib import Path
import numpy as np
import ctypes as C
import sys,json,time
state=Path.home()/'.local/state/nemo75/prof'
ffi=C.CDLL(str(state/'sim.so'))
ffi.simulate.restype=None

def simulate(tr,hot,freq,boost,cap,period=0,shift=1):
    w,n,_=tr.shape
    out=np.empty((w,n),dtype='i')
    args=[np.ascontiguousarray(x,dtype='i') for x in (hot,freq)]
    args+=[np.ascontiguousarray(tr,dtype='u1'),np.ascontiguousarray(cap,dtype='i')]
    ffi.simulate(w,n,boost,*[C.c_void_p(x.ctypes.data) for x in args],period,shift,C.c_void_p(out.ctypes.data))
    assert out[0,0]>=0
    return out

def load(tag):
    data=np.load(state/(tag+'.npz'))
    prior=data['prior'].astype('i')
    cap=data['slots'].astype('i')
    traces=[]
    for i in range(len([k for k in data if k.startswith('out')])):
        pf=data['in'+str(i)]
        calls=data['out'+str(i)]
        assert len(pf)==28 and len(pf)==calls.shape[1]
        tails={}
        for tail in (8,16,32,64,128,256,512,1024,2048,4096):
            tails[tail]=np.stack([np.bincount(x[-tail:].ravel(),minlength=512) for x in pf]).astype('i')
        traces.append((tails,calls))
    return traces,prior,cap

def decide(scores,cap):
    order=(-scores).argsort(axis=1,kind='stable')
    rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.arange(512)[None,:],axis=1)
    return rank<cap[:,None]

def assess(inputs,tail,weight,boost=128,promote=True,period=0,shift=1,base_weight=1):
    traces,prior,cap=inputs
    resident=decide(prior,cap)
    counts=[]
    for tails,calls in traces:
        scores=((prior*base_weight)+(tails[tail]*weight)).astype('i')
        if promote:
            assert np.all((tails[tail]==0)|(tails[4096]>0))
            hot=decide(np.where(resident|(tails[4096]>0),scores,-1),cap)
        else:hot=resident
        d=simulate(calls,hot,scores,boost,cap,period,shift)
        counts.append([int(d.sum()),int((d>0).sum()),int(np.maximum(0,d-1).sum()),int((hot&~resident).sum())])
    return dict(tail=tail,weight=weight,boost=boost,promote=promote,period=period,shift=shift,
        prior=base_weight,mean=np.array(counts).mean(axis=0).round(2).tolist(),miss=[v[0] for v in counts])

def compare(tag):
    train=load(tag)
    rows=[]
    def record(*args,**kw):rows.append(assess(train,*args,**kw))
    record(4096,8192/3840,promote=False)
    record(4096,0)
    for tail in (8,16,32,64,128,256,512,1024,2048,4096):
        for weight in (.25,1,2,4,8,16,32,64,128):
            record(tail,weight)
    print(tag,rows[:2],flush=True)
    by_miss=lambda row:row['mean'][0]
    by_cost=lambda row:row['mean'][0]+row['mean'][2]
    best=min(rows,key=by_cost)
    print('best prior',best,flush=True)
    for policy in [best,dict(tail=4096,weight=0),dict(tail=4096,weight=8192/3840)]:
        for period in (0,8,16,32,64):
            for boost in (16,32,64,128,256,512,2048):
                record(policy['tail'],policy['weight'],period=period,boost=boost)
    print('best misses',min(rows,key=by_miss),'best cost',min(rows,key=by_cost),flush=True)
    Path(__file__).with_name(tag+'_sim.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    for tag in sys.argv[1:]:compare(tag)
