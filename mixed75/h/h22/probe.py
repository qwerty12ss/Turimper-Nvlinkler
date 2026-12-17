"""Both spare SM75 devices. Compare exact control and tolerances after adaptation."""
import os,sys,csv,json
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-PAIR-B0,GPU-PAIR-B1'
sys.path.insert(0,'src')
from h22_ops import *
from h22_fit import *
from test_fit import synthetic
# Test uses real projection weights, synthetic model inputs and a real CPU update.
def run(dev,fit,f,data):
    r=t.cuda.Stream()
    with t.cuda.stream(r):
        mod=Hooks(True,so=Path('lab/h22.so').resolve())
        pw=f.p.half().cuda()
        cw=f.c.half().cuda()
        mod.weights(pw,cw)
        one=data[0]
        x=t.from_numpy(one['y'].copy()).cuda()
        coef=t.randn((8,2,2,128),device='cuda',dtype=t.half)[:,1]
        h=t.randn(8,2048,device='cuda',dtype=t.half)
        state=t.randn(8,2048,device='cuda')
        u=t.randn(7,16,device='cuda')
        ids=t.randint(0,V,(7,16),dtype=t.int32,device='cuda')
        anchor=t.tensor([71],device='cuda')
        lab=t.arange(8,dtype=t.int32,device='cuda')+111
        path=t.arange(8,dtype=t.int32,device='cuda').flip(0)
        count=t.tensor([6],dtype=t.int32,device='cuda')
        wire=fit.wire().pin_memory()
        host=t.zeros((PACK,ROW.itemsize),dtype=t.uint8,pin_memory=True)
        for group in range(3):
            y=mod.down(x,coef);mod.norm(state,h);mod.top(ids,u,anchor)
        t.cuda.synchronize()
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=r):
            y=mod.down(x,coef);mod.norm(state,h);mod.top(ids,u,anchor)
        graph.replay();t.cuda.synchronize()
        assert t.equal(x.view(t.int16),y.view(t.int16))
        mod.install(7,wire);graph.replay()
        mod.emit(lab,path,count,h,host[0].data_ptr())
        t.cuda.synchronize()
        captured=host.numpy().view(ROW).reshape(-1)[0]
        for k,src in [('y',x),('coef',coef),('state',state),('h',h[1:]),('ids',ids),('unary',u),('teacher',h),('gold',lab),('path',path)]:
            assert captured[k].tobytes()==src.cpu().numpy().tobytes(),k
        assert captured['anchor']==71 and captured['stamp']==2207 and captured['n']==6
        chk=x.float()+(x.float()@mod.A.T.float())@mod.B.float()/math.sqrt(8)
        err=float((y.float()-chk).abs().max())
        assert err<2e-5 and (y!=x).sum()>10
        assert t.equal(pw,fit.p['P'].half().cuda()) and t.equal(cw,fit.p['C'].half().cuda())
        def measure(bits,with_dma):
            mod.install(bits,wire if bits==7 else fit.p['P'].flatten().half() if bits else None)
            def loop():
                for j in range(32):
                    graph.replay()
                    if with_dma:mod.emit(lab,path,count,h if bits==7 else None,host[j].data_ptr())
            for _ in range(4):loop()
            t.cuda.synchronize()
            events=[t.cuda.Event(enable_timing=True) for _ in range(32)]
            for e in events:e.record()
            t.cuda.synchronize()
            for j,e in enumerate(events):
                if j:loop()
                e.record()
            t.cuda.synchronize()
            dt=np.array([a.elapsed_time(b)*1000/32 for a,b in zip(events,events[1:])])
            row=dict(card=dev+1,bits=bits,copy=with_dma,median_us=round(float(np.median(dt)),4),p95_us=round(float(np.percentile(dt,95)),4),err=err)
            print(row,flush=True);rows.append(row)
        for bits in (0,1,7):
            measure(bits,False)
            if bits:measure(bits,True)
        mod.restore()
        graph.replay()
        assert t.equal(pw.cpu(),f.p.half()) and t.equal(cw.cpu(),f.c.half())
        assert t.equal(y.view(t.int16),x.view(t.int16))
        print('restored',dev+1,flush=True)
rows=[]
t.manual_seed(2207);f=Frozen();data=synthetic(f);fit=Learner(f,7)
fit.fit(data);fit.fit(data)
for dev in (0,1):
    t.cuda.set_device(dev)
    run(dev,fit,f,data)
with open('data/probe.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
