from pathlib import Path
import numpy as np,torch,sys,os,time,importlib.util,json,statistics as st
from types import SimpleNamespace as NS
home=Path(__file__).parent.resolve()
orig=Path(os.environ['er4'])
dst=Path(os.environ['er5'])
assert (dst/'STOP').exists() and (orig/'STOP').exists()
src=Path(os.environ['p'])/'tp2-hc-g-1214'
def load(root,name):
    f=importlib.util.spec_from_file_location(name,root/'hcfast.py')
    a=importlib.util.module_from_spec(f)
    f.loader.exec_module(a)
    return a
class GatedResidual:
    def __init__(self,d,u):
        self.use_combine=d.shape[0]>256
        self.hc_count=4;self.hc_lowrank=256;self.hidden_size=2048
        self.input_mix_weight_down_block_inject=self.input_mix_weight_down=NS(weight=d)
        self.input_mix_weight_up=NS(weight=u)
def check(rank):
    torch.cuda.set_device(rank)
    assert '2080 Ti' in torch.cuda.get_device_name()
    torch.manual_seed(456+rank)
    a=load(orig,'src_hc');b=load(dst,'dst_hc')
    weights=np.memmap(src/f'hc-weights-{rank}.bin',mode='r',dtype='<f2')
    dims=json.loads((src/f'hc-weights-{rank}.json').read_text())
    layers=[];offset=0
    for i,_,_,_,shapes in dims:
        tensors=[]
        for shape in shapes:
            end=offset+int(np.prod(shape))
            tensors.append(torch.from_numpy(weights[offset:end].copy()).view(*shape).cuda());offset=end
        norm,d,u=tensors
        layers.append(GatedResidual(d,u))
    model=NS(modules=lambda:layers)
    clone=lambda w:[v.clone() for v in w]
    def different(x,y):return (x.view(torch.int16)!=y.view(torch.int16)).sum()
    a.install(model);b.install(model)
    raw=clone(a.weights)
    x=torch.randn((8,8192),dtype=torch.float16,device='cuda')
    checks=[];outputs=[]
    for name,q in [('old',a),('new',b)]:
        q.layout(True)
        y=[q.run(m,x,True) for m in layers]
        graphs=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs,stream=torch.cuda.current_stream()):
            ans=[q.run(m,x) for m in layers]
        graphs.replay()
        if name=='old':outputs=y
        else:
            for z1,z2,c in zip(outputs,y,ans):
                for v,w in zip(z1,z2):
                    if v is not None:checks.append(different(v,w))
                checks.append(different(c[0],z1[0]))
                if c[1] is not None:checks.append(different(c[1],z1[1]))
        q.layout(False)
        times=[]
        for rep in range(10):
            torch.cuda.synchronize()
            t0=time.perf_counter();q.layout(True);torch.cuda.synchronize();t1=time.perf_counter()
            for i in range(10):graphs.replay()
            torch.cuda.synchronize();t2=time.perf_counter();q.layout(False)
            torch.cuda.synchronize();t3=time.perf_counter()
            times.append(((t1-t0)*1000,(t2-t1)*100,(t3-t2)*1000))
            for z,v in zip(q.weights,raw):checks.append(different(z,v))
        print('HC LAYOUT',rank,name,[round(st.median(vals),4) for vals in zip(*times)],flush=True)
    total=torch.stack(checks).sum().item()
    assert total==0,total
    print('HC exact',rank,len(checks),total,flush=True)
torch.set_num_threads(1)
for r in [0,1]:
    with torch.cuda.device(r),torch.cuda.stream(torch.cuda.Stream(device=r)):check(r)
