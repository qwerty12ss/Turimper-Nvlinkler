"""Private SM75. Last grouped input, actual N=8 MLP and grouped output, K7 graph."""
import sys,os,time,csv
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-PAIR-B0,GPU-PAIR-B1'
sys.path[:0]=[str(Path(__file__).parent/'src'),os.environ['E']]
os.environ['TRITON_CACHE_DIR']=str(Path.cwd()/'lab/triton')
from h22_fit import *
from h22_ops import *
from reconstruct import compare
import p13,split13,transport12
def trial(f,device):
    t.manual_seed(125)
    model=get('layers.4.mlp_conv.base_kernel').half().cuda()
    w=p13.pack(get('layers.4.mlp_conv.kernel_projection.weight').half().cuda())
    op=Hooks(True)
    op.weights(f.p.half().cuda(),model[1])
    op.inner(model[0],w)
    x=t.randn((8,DIM),device='cuda',dtype=t.half)*.018
    g,up,dn=(q.half().cuda() for q in (f.gate,f.up,f.down))
    s=t.ones(8,device='cuda')
    residual=(t.randn_like(x)*5).bfloat16().view(t.int16)
    norm=f.norm.half().cuda()
    def bf(v):return v.bfloat16().float()
    def forward():
        v,d=split13.launch(9,x,w,model[0],True)
        op.pre(x,d)
        ga=bf((v@g.T).float()*32)
        u=bf((v@up.T).float()*32)
        z=bf(bf(ga*ga.sigmoid())*u).half()
        left=z[:,:3072]@dn[:,:3072].T
        right=z[:,3072:]@dn[:,3072:].T
        y=op.down(left+right,d[:,1],s)
        h,r=transport12.finish(y,model[1],d[:,1],s,residual,norm,6)
        op.norm(r,h)
        return h,r,d
    for _ in range(3):ref,state,delta=forward()
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=t.cuda.current_stream()):a,b,d=forward()
    graph.replay()
    assert t.equal(a,ref) and t.equal(b,state) and t.equal(d,delta)
    rows=[]
    for bits in (8,16,32,56,63):
        fit=Learner(f,bits)
        op.install(bits,fit.wire());graph.replay()
        raw=np.array(op.record.cpu().numpy().view(ROW),copy=True)
        assert t.equal(a,ref) and t.equal(b,state) and t.equal(d,delta)
        assert raw['x'].tobytes()==x.cpu().numpy().tobytes()
        assert raw['pre'].tobytes()==d[:,0].contiguous().cpu().numpy().tobytes()
        assert raw['coef'].tobytes()==d[:,1].contiguous().cpu().numpy().tobytes()
        acc=compare(f,raw)
        assert acc['y']<.05 and acc['pre']<.01 and acc['post']<.01
        for _ in range(3):
            fit.step({k:t.randn_like(q)*.001 for k,q in fit.p.items()})
        wire=fit.wire().pin_memory()
        t.cuda.synchronize()
        tic=time.perf_counter();op.install(bits,wire);t.cuda.synchronize()
        install=(time.perf_counter()-tic)*1e6
        graph.replay()
        assert t.isfinite(a).all()
        changed=int((a!=ref).sum());assert changed>0
        if bits&8:assert t.equal(p13.unpack(op.D).cpu(),pack13(fit.p['D']))
        if bits&32:assert t.equal(p13.unpack(op.J).cpu(),pack13(fit.p['J']))
        begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
        times=[]
        for j in range(9):
            begin.record()
            for _ in range(40):graph.replay()
            end.record();end.synchronize();times.append(begin.elapsed_time(end)*25)
        op.restore();graph.replay()
        assert t.equal(a,ref) and t.equal(b,state) and t.equal(d,delta)
        row=dict(card=device+1,bits=bits,changed=changed,restored=1,med_us=np.median(times),install_us=install,**acc)
        print(device+1,bits,changed,round(row['med_us'],2),round(install,2),round(acc['y'],6))
        rows.append(row)
    return rows
f=Frozen();f.need_mlp();out=[]
for d in range(2):
    t.cuda.set_device(d)
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():out+=trial(f,d)
with open('data/actual.csv','w') as stream:
    w=csv.DictWriter(stream,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('actual OK')
