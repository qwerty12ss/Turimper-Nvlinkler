import os,csv
import bench as b
from bench import t,init,np
def run():
    primary=t.cuda.Stream(priority=-1);second=t.cuda.Stream()
    x=init((7,2048));w=init((24576,2048));out=t.empty((7,24576),dtype=t.float16,device='cuda')
    log=t.zeros((32,7,2048),dtype=t.float16,device='cuda')
    read=t.empty(224*4240,dtype=t.uint8,device='cuda')
    response=t.empty_like(read,device='cpu',pin_memory=True)
    master=t.randn(256,2048,dtype=t.float16,pin_memory=True)
    upd=t.empty_like(master,device='cuda')
    def fn(op):
        fork=op in ['xfer','both','uploadlog']
        if fork:
            second.wait_stream(primary)
            with t.cuda.stream(second):
                response.copy_(read,non_blocking=True)
                if op!='uploadlog':upd.copy_(master,non_blocking=True)
        for i in range(32):
            if op in ['log','both','uploadlog']:log[i].copy_(x)
            t.mm(x,w.T,out=out)
        if fork:primary.wait_stream(second)
    ops=['base','xfer','log','both','uploadlog']
    gs={}
    t.cuda.synchronize()
    with t.cuda.stream(primary):
        for op in ops:
            for _ in range(3):fn(op)
            t.cuda.synchronize()
            g=t.cuda.CUDAGraph()
            with t.cuda.graph(g,stream=primary):fn(op)
            gs[op]=g
            for _ in range(4):g.replay()
        t.cuda.synchronize()
        rng=np.random.default_rng(42)
        samples=[]
        for repeat in range(33):
            for op in rng.permutation(ops):
                a=t.cuda.Event(enable_timing=True);z=t.cuda.Event(enable_timing=True)
                a.record();gs[op].replay();z.record()
                samples.append((repeat,op,a,z))
        t.cuda.synchronize()
        for repeat,op,a,z in samples:
            rows.append(dict(card=dev+1,repeat=repeat,op=op,us=round(1000*a.elapsed_time(z),3)))
    for op in ops:
        print(dev+1,op,np.median([r['us'] for r in rows if r['op']==op and r['card']==dev+1]),flush=True)
rows=[]
for dev in [0,1]:
    t.cuda.set_device(dev)
    assert t.cuda.get_device_capability()==(7,5)
    run()
with open('data/sharing.csv','w') as f:
    q=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');q.writeheader();q.writerows(rows)
os.environ['DELAYED']='1'
import projection
