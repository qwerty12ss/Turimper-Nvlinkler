"""SM75 lower-level cost probes, no service. CUDA Graph timing, seeded inputs."""
import os,sys,time,csv,math,gc
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==['GPU-PAIR-B0','GPU-PAIR-B1']
import numpy as np
import torch as t
t.set_num_threads(1)
assert t.cuda.device_count()==2
t.manual_seed(220)
result_file="bench.csv"
def init(shape,scale=.02,dtype=t.float16):
    return t.randn(shape,device='cuda',dtype=dtype)*scale
def probe(label,fn,n=40):
    for _ in range(7):out=fn()
    t.cuda.synchronize()
    del out
    m=t.cuda.memory_allocated()
    t.cuda.reset_peak_memory_stats()
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=st):
        outputs=fn()
    for _ in range(24):graph.replay()
    t.cuda.synchronize()
    peak=(t.cuda.max_memory_allocated()-m)/2**20
    # Amortize Python, time on device, 21 samples after warmup.
    events=[t.cuda.Event(enable_timing=True) for i in range(22)]
    for e in events:e.record(st)
    t.cuda.synchronize()
    for i,e in enumerate(events):
        if i:
            for j in range(n):graph.replay()
        e.record(st)
    t.cuda.synchronize()
    arr=[1000*a.elapsed_time(b)/n for a,b in zip(events,events[1:])]
    if outputs.is_cuda:assert t.isfinite(outputs).all().item(),label
    q=dict(card=dev+1,op=label,repeat=n,median_us=round(float(np.median(arr)),4),p95_us=round(float(np.percentile(arr,95)),4),peak_MiB=round(peak,4))
    with open('data/'+result_file,'a') as f:
        w=csv.DictWriter(f,fieldnames=q,lineterminator='\n')
        if not f.tell():w.writeheader()
        w.writerow(q)
    print(dev+1,label,q['median_us'],q['peak_MiB'],flush=True)
def forward(r):
    # Input scale and 1/sqrt(rank) folded into A during publication.
    x=init((7,2048),3)
    a=init((2048,r))
    b=init((r,2048))
    c=init((r,256));y=init((7,256))
    probe('apply_h'+str(r),lambda:t.addmm(x,x@a,b))
    probe('apply_edge'+str(r),lambda:t.addmm(y,x@a,c))
    wire=t.randn(2048*r*2,dtype=t.float16,pin_memory=True)
    buf=t.empty_like(wire,device='cuda')
    probe('h2d_h'+str(r),lambda:buf.copy_(wire,non_blocking=True))
def costs():
    for r in [8,32]:forward(r)
    x=init((112,128),1)
    w=init((128,256));v=init((256,128));u=init((128,1))
    probe('mlp112x128x256x128x1',lambda:((x@w).relu()@v).relu()@u)
    pack=t.empty((128,4160+16),dtype=t.uint8,device='cuda')
    host=t.empty_like(pack,device='cpu',pin_memory=True)
    probe('d2h128x4176',lambda:host.copy_(pack,non_blocking=True))
    block=init((7,2048),3)
    ring=t.zeros((32,7,2048),device='cuda',dtype=t.float16)
    probe('log7x2048',lambda:ring[0].copy_(block))
    slim=init((24576,2048))
    probe('existing_slim_matmul',lambda:block@slim.T)
    for r in (8,32):
        a=init((2048,r));b=init((r,2048))
        probe('slim_plus_h'+str(r),lambda:t.addmm(block,block@a,b)@slim.T)
def train(r,op):
    n=128
    w=256 if op=='edge' else 2048
    a=init((2048,r));b=init((r,w))
    x=init((n,2048),1)
    x0=init((n,w),1)
    ids=t.randint(0,24576,(n,17),device='cuda')
    targets=t.randint(0,17,(n,1),device='cuda')
    ref=t.full_like(targets,-1/n,dtype=t.float32)
    tab=init((24576,2048))
    sample=init((n,17,w))
    P=[y.float() for y in (a,b)]
    M=[t.zeros_like(y) for y in P];V=[t.zeros_like(y)for y in P]
    def step():
        z=x@a
        h=t.addmm(x0,z,b)
        if op=='local':
            # Optimistic unsharded local softmax. Missing TP2 reductions are not timed.
            q=t.softmax(h@tab.T,-1,dtype=t.float32).mul_(1/n)
            q.scatter_add_(1,targets,ref)
            dh=q.half()@tab
        else:
            sub=tab[ids] if op=='gather' else sample
            logits=t.bmm(sub,h.unsqueeze(-1)).squeeze(-1)
            q=t.softmax(logits,-1,dtype=t.float32).mul_(1/n)
            q.scatter_add_(1,targets,ref)
            dh=t.bmm(q.half().unsqueeze(1),sub).squeeze(1)
        da=x.T@(dh@b.T)
        db=z.T@dh
        for g,p,m,v,dest in zip((da,db),P,M,V,(a,b)):
            g=g.float()
            m.lerp_(g,.1);v.mul_(.99).addcmul_(g,g,value=.01)
            p.addcdiv_(m,v.sqrt().add_(1e-6),value=-.0001)
            dest.copy_(p)
        return a
    probe('train_'+op+str(r),step,8 if op=='local' else 12)
    assert t.isfinite(b).all().item()
if __name__=='__main__':
    for dev in [0,1]:
        t.cuda.set_device(dev)
        assert t.cuda.get_device_capability()==(7,5)
        st=t.cuda.Stream()
        with t.cuda.stream(st):
            costs()
            for op in ('edge','gather','local'):
                for r in (8,32):train(r,op)
        t.cuda.synchronize()
