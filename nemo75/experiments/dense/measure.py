"""Microbenchmark of the verification projections. No change to model tensors."""
from statistics import median
import ctypes as C
import random

def dense_timing(m,tag='panel',trials=5):
    lib=C.CDLL(str(STATE/'prof/panel.so'))
    op=lib.bench
    op.argtypes=[C.c_int]*4+[C.c_void_p]*3+[C.c_int,C.c_void_p]
    all_data=[]
    rng=random.Random(384)
    shapes=[(131072,3072),(9264,3072),(2048,3072),(6144,3072),
            (1536,1536),(1536,4096),(3072,2048),(3072,6144)]
    for width in (2,3):
        for n,k in shapes:
            count=min(max(4,2**28//(n*k)),96)
            by_device=[]
            for d in (0,1):
                with torch.cuda.device(d):
                    w=m.head[d]
                    assert w.numel()>=n*k and w.is_contiguous()
                    x=torch.randn(width,k,device=d)
                    y=torch.empty(width,n,device=d)
                    stream=torch.cuda.current_stream(d)
                    args=(width,n,k,w.data_ptr(),x.data_ptr(),y.data_ptr(),n,stream.cuda_stream)
                    assert op(0,*args)==0
                    ref=y.clone()
                    for mode in range(12):
                        y.fill_(float('nan'))
                        assert op(mode,*args)==0 and torch.equal(y,ref)
                    by_device.append((args,x,y,stream))
            for rep in range(trials):
                modes=list(range(12))
                rng.shuffle(modes)
                for mode in modes:
                    events=[]
                    for d,(args,x,y,stream) in enumerate(by_device):
                        with torch.cuda.device(d):
                            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                            events.append((a,b))
                            assert op(mode,*args)==0
                            a.record(stream)
                            for _ in range(count):
                                assert op(mode,*args)==0
                            b.record(stream)
                    sync()
                    us=[round(a.elapsed_time(b)*1000/count,3) for a,b in events]
                    all_data.append(dict(width=width,n=n,k=k,trial=rep,mode=mode,us=us))
            vals=[round(median(t for r in all_data if r['width']==width and r['n']==n and r['k']==k and r['mode']==mode for t in r['us']),2) for mode in range(12)]
            print("panel",width,n,k,vals.index(min(vals)),vals,flush=True)
            (here/'experiments/dense'/(tag+'.json')).write_text(json.dumps(all_data,indent=1))
    return all_data
panels=dense_timing(m)
