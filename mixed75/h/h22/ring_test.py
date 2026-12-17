import os,sys,csv
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-PAIR-B0,GPU-PAIR-B1'
sys.path.insert(0,'src')
from h22_ops import *
t.manual_seed(557)
def run(dev):
    m=Hooks(True,so=Path('lab/h22.so').resolve())
    q=Ring(m)
    host=[t.zeros(32*ROW.itemsize,dtype=t.uint8,pin_memory=True) for i in range(3)]
    y=t.randn(8,2048,device='cuda',dtype=t.float16)
    state=t.randn(8,2048,device='cuda')
    coeff=t.randn(8,2,2,128,device='cuda',dtype=t.float16)[:,1]
    ids=t.randint(0,200000,(7,16),dtype=t.int32,device='cuda')
    logits=t.randn(7,16,device='cuda')
    anchor=t.tensor([100],device='cuda')
    path=t.arange(8,dtype=t.int32,device='cuda')
    gold=t.arange(32*8,dtype=t.int32,device='cuda').view(32,8)
    count=t.tensor([7],dtype=t.int32,device='cuda')
    w=t.randn(24576,2048,dtype=t.half,device='cuda')*.02
    for busy in [0,1]:
        stream0=t.cuda.current_stream()
        for _ in range(10):
            z=m.down(y,coeff);m.norm(state,z);m.top(ids,logits,anchor)
            scratch=z[1:]@w.T
        t.cuda.synchronize()
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream0):
            z=m.down(y,coeff);m.norm(state,z);m.top(ids,logits,anchor)
            if busy:scratch=z[1:]@w.T
        for bits in [0,1,7]:
            q.reset(bits);m.flag.fill_(bits)
            def step(i):
                outputs=[]
                for j in range(32):
                    graph.replay()
                    if bits:
                        q.add(gold[j],path,count,y)
                        if j in [15,31]:
                            outputs.append(q.flush(host[i%3][(j-15)*q.width:]))
                for e in outputs:stream0.wait_event(e)
            for i in range(4):step(i)
            events=[t.cuda.Event(enable_timing=True)for _ in range(32)]
            for e in events:e.record()
            t.cuda.synchronize()
            for i,e in enumerate(events):
                if i:step(i)
                e.record()
            t.cuda.synchronize()
            dt=np.array([a.elapsed_time(b)*1000/32 for a,b in zip(events,events[1:])])
            if bits:
                for h in host:
                    a=q.unpack(h,32)
                    assert (a['stamp']==2207).all() and (a['n']==7).all()
                    assert np.array_equal(a['gold'],gold.cpu().numpy())
                    for k,v in [('path',path),('h',z[1:]),('ids',ids),('unary',logits)]+([('coef',coeff),('y',y),('state',state),('teacher',y)] if bits==7 else []):
                        assert (a[k]==v.cpu().numpy()).all(),k
            row=dict(card=dev+1,busy=busy,bits=bits,median_us=round(float(np.median(dt)),4),p95_us=round(float(np.percentile(dt,95)),4))
            print(row,flush=True);rows.append(row)
rows=[]
for d in range(2):
    t.cuda.set_device(d)
    with t.cuda.stream(t.cuda.Stream()):run(d)
with open('data/ring.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
