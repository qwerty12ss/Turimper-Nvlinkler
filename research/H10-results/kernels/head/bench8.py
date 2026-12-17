import json,csv,os,sys,struct,statistics,random
import torch,numpy as np
from pathlib import Path
from h10_head import prepack,project
here=Path(__file__).resolve().parent
lab=here.parent
f9=lab.parent/'tp2-H9-final-1215'
sys.path.insert(0,str(f9))
from reduce75 import exact
root=Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8'
name='lm_head.weight'
file=root/json.loads((root/'model.safetensors.index.json').read_text())['weight_map'][name]
with file.open('rb') as f:
 n=struct.unpack('<Q',f.read(8))[0]
 meta=json.loads(f.read(n))[name]
assert meta['dtype']=='BF16' and meta['shape']==[248320,2048]
raw=np.memmap(file,dtype='<u2',mode='r',offset=8+n+meta['data_offsets'][0],shape=tuple(meta['shape']))
tmp=Path((lab/'private_path').read_text().strip())
def samples():
 vectors=[]
 for k in (128,256,512):
    fs=sorted(tmp.glob('auditD*/'+str(k)+'-core-L/hidden.raw'))
    assert fs
    ts=np.fromfile(fs[0],dtype=np.float16).reshape(-1,8,2048)
    assert len(ts)>=4
    for p in (0,3,len(ts)-1):vectors.append((k,p,torch.from_numpy(ts[p]).cuda()))
 vectors.append((0,0,torch.zeros((8,2048),dtype=torch.float16,device='cuda')))
 return vectors
def measure(r):
 w=torch.from_numpy(np.array(raw[r*124160:(r+1)*124160])).view(torch.bfloat16).half().to('cuda')
 pw=prepack(w)
 pts=samples()
 variants=list(range(9))
 stats={i:dict(gpu=3+r,mode=i,packed=(i>=6),differing=0,local_errors=0,top1_errors=0,tile_errors=0,numel=0) for i in [-1]+variants}
 for k,p,x in pts:
    ref=torch.nn.functional.linear(x,w)
    pairs=exact(ref,2048,r*124160)
    vals,ids=torch.nn.functional.pad(ref,(0,61*2048-124160),value=-float('inf')).view(8,61,2048).max(-1)
    ids=ids+2048*torch.arange(61,device='cuda')
    assert torch.isfinite(ref).all()
    for i in variants:
        v=pw if i>=6 else w
        a,ts,y=project(x,v,r,i,True)
        b,_,_=project(x,v,r,i,False,False)
        z=stats[i]
        z['differing']+=int((y.view(torch.int16)!=ref.view(torch.int16)).sum())
        z['local_errors']+=int((pairs!=a).sum())
        z['top1_errors']+=int((pairs!=b).sum())
        z['tile_errors']+=int((ts[...,1]!=ids).sum()+(ts[...,0]!=vals).sum())
        z['numel']+=ref.numel()
    stats[-1]['numel']+=ref.numel()
 x=pts[0][-1]
 graph={}
 for i in [-1]+variants:
    def call():
        if i<0:return exact(torch.nn.functional.linear(x,w),2048,124160*r)
        return project(x,pw if i>=6 else w,r,i,False,True)
    for _ in range(3):call()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        for _ in range(10):out=call()
    for _ in range(2):g.replay()
    graph[i]=g
 timings={i:[] for i in graph}
 rng=random.Random(44)
 for rnd in range(13):
    order=list(graph);rng.shuffle(order)
    for i in order:
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();graph[i].replay();b.record();b.synchronize()
        timings[i].append(a.elapsed_time(b)*100)
 for i,z in stats.items():
    z['us']=round(statistics.median(timings[i]),3)
    z['p90_us']=round(float(np.percentile(timings[i],90)),3)
    print(z,flush=True)
 return list(stats.values())
rows=[]
assert torch.cuda.device_count()==2
for r in [0,1]:
 assert '2080 Ti' in torch.cuda.get_device_name(r)
 with torch.cuda.device(r),torch.cuda.stream(torch.cuda.Stream(device=r)):
    rows.extend(measure(r))
    with open(here/'head8.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
