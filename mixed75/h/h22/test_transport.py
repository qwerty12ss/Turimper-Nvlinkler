"""Actual P13 convolution and transport12.finish on spare SM75. Synthetic inputs."""
import os,sys,math,csv
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-PAIR-B0,GPU-PAIR-B1'
sys.path.insert(0,os.environ['E'])
from types import SimpleNamespace as NS
from h22_fit import *
from h22_ops import *
import h22_engine as runtime
import transport12,split13,p13
from test_fit import synthetic
os.environ['TRITON_CACHE_DIR']=str(Path.cwd()/'lab/triton')
def probe(device,f,fit):
    t.manual_seed(897)
    op=Hooks(True)
    runtime.engine=NS(op=op)
    proj=f.p.half().cuda()
    base=get('layers.4.mlp_conv.base_kernel').half().cuda()
    op.weights(proj,base[1])
    wire=fit.wire().pin_memory()
    norm=f.norm.half().cuda()
    before=t.randn((8,DIM),dtype=t.float16,device='cuda')
    k=get('layers.4.mlp_conv.kernel_projection.weight').half().cuda()
    convw=split13.pack(k,2)
    assert t.equal(k,p13.unpack(convw))
    x,d=split13.launch(9,before,convw,base[0],True)
    # Exercise both TP slices of the actual trained MLP down projection, restoring row scales.
    gates=get('layers.4.mlp.gate_proj.weight').half().cuda()
    up=get('layers.4.mlp.up_proj.weight').half().cuda()
    down=get('layers.4.mlp.down_proj.weight').half().cuda()
    gu=(x@gates.T).float()*32
    z=(x@up.T).float()*32
    payload=t.nn.functional.silu(gu)*z
    scale=t.exp2(t.arange(8,device='cuda',dtype=t.float32))
    scale*=t.pow(2.,t.ceil(t.log2((payload.abs().max()/500).clamp(min=1))))
    red=[(payload[:,j:j+3072]/scale[:,None]).half()@down[:,j:j+3072].T.contiguous() for j in (0,3072)]
    y=red[0]+red[1]
    assert t.isfinite(y).all()
    residual=(t.randn((8,DIM),device='cuda')*30).bfloat16().view(t.int16)
    def forward():
        v=runtime.before(y,d[:,1],scale)
        out,state=transport12.finish(v,base[1],d[:,1],scale,residual,norm,6)
        runtime.norm(state,out)
        return out,state
    ref,s=transport12.finish(y,base[1],d[:,1],scale,residual,norm,6)
    assert t.isfinite(ref).all()
    for _ in range(5):forward()
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=t.cuda.current_stream()):a,b=forward()
    g.replay()
    assert t.equal(a.view(t.int16),ref.view(t.int16)) and t.equal(s,b)
    op.install(7,wire)
    g.replay()
    expected=(y.float()+(y.float()@op.A.T.float())@op.B.float()/math.sqrt(8)).half()
    x1,s1=transport12.finish(expected,base[1],d[:,1],scale,residual,norm,6)
    raw=op.record.cpu().numpy().view(ROW)[0]
    assert raw['state'].tobytes()==b.view(t.bfloat16).float().cpu().numpy().tobytes()
    assert raw['y'].tobytes()==(y.float()*scale[:,None]/256).half().cpu().numpy().tobytes()
    assert raw['coef'].tobytes()==d[:,1].contiguous().cpu().numpy().tobytes()
    assert raw['h'].tobytes()==a[1:].cpu().numpy().tobytes()
    ss=as_cpu(raw['state'])
    approx=ss*t.rsqrt(ss.square().mean(-1,keepdim=True)+1e-6)*f.norm
    err=float((approx-a.float().cpu()).norm()/a.float().norm().cpu())
    assert err<.025
    row=dict(card=device+1,changes=(a!=ref).sum().item(),before_error=(a!=x1).sum().item(),normerr=err,
             max_abs=float((a-x1).abs().max()),restore=int(t.equal(b,s)))
    assert row['changes']>0 and row['before_error']<=32
    op.restore()
    g.replay()
    assert t.equal(a.view(t.int16),ref.view(t.int16)) and t.equal(s,b)
    row['restore']=1
    print(row,flush=True)
    return row
f=Frozen();l=Learner(f,7);rows=[]
for i in range(4):l.fit(synthetic(f))
for dev in [0,1]:
    t.cuda.set_device(dev)
    with t.cuda.stream(t.cuda.Stream()):rows.append(probe(dev,f,l))
with open('data/transport.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('transport OK')
