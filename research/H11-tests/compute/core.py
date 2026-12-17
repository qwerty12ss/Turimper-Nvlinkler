"""Shared graph/timing machinery on two real 2080 Ti. Import inside the scheduled GPU slot only."""
import os,sys,importlib.util,pathlib,json,random,statistics as st,csv,hashlib,struct
from pathlib import Path
import numpy as np
import torch
home=Path(__file__).parent.resolve()
perf=Path(os.environ['PERF11'])
base=Path(os.environ['BASE11'])
root=Path(os.environ.get('H11_FP8_ROOT',str(Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8')))
prefix='model.language_model.layers.'
meta=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
layers=sorted(int(n[len(prefix):].split('.')[0]) for n in meta if n.startswith(prefix) and n.endswith('.linear_attn.out_proj.weight'))
assert len(layers)==30
headers={}
def weight(l,t):
    n=prefix+str(l)+'.'+t+'.weight'; f=root/meta[n]
    if f not in headers:
        with f.open('rb') as h:
            size=struct.unpack('<Q',h.read(8))[0]
            headers[f]=json.loads(h.read(size)),size+8
    hd,offset=headers[f]; d=hd[n]
    assert d['dtype']=='BF16'
    return np.memmap(f,mode='r',dtype='<u2',offset=offset+d['data_offsets'][0],shape=tuple(d['shape']))
with np.errstate(over='ignore',invalid='ignore'):
    bf16_to_f16=(np.arange(65536,dtype=np.uint32)<<16).view(np.float32).astype(np.float16)
def projection(l,r):
    get=lambda key:weight(l,'linear_attn.in_proj_'+key)
    q,k,v=np.split(get('qkv'),(2048,4096))
    def split(lst):return torch.from_numpy(bf16_to_f16[np.concatenate([np.split(i,2)[r] for i in lst])]).contiguous().cuda()
    return split((q,k,v,get('z'))),split((get('b'),get('a')))
def load_x(r):
    # Captured hidden states entering the MoE of a real control run. Compatible [8,2048] shape.
    return [torch.from_numpy(np.fromfile(perf/f'tp2-ncu-5-1214/control/sample-{tag}-{r}/4',dtype='<f2').reshape(8,2048)).cuda()
            for tag in ('jsonedit','diffedit','last')]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def init():
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='3,4'
    assert torch.cuda.device_count()==2
    for r in range(2):
        name=torch.cuda.get_device_name(r)
        assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in name
        print('TP rank',r,name,'torch',torch.__version__,flush=True)
    torch.manual_seed(7411)
    return [torch.cuda.Stream(device=r) for r in range(2)]
def diff(a,b):
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        return sum(diff(i,j) for i,j in zip(a,b))
    assert a.dtype==b.dtype and a.shape==b.shape
    if a.is_floating_point():assert bool(torch.isfinite(a).all())
    typ={2:torch.int16,4:torch.int32,8:torch.int64,1:torch.uint8}[a.element_size()]
    return int((a.contiguous().view(typ)!=b.contiguous().view(typ)).sum())
def capture(s,fn,n):
    for _ in range(3):fn()
    s.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=s):
        for _ in range(n):fn()
    for _ in range(3):g.replay()
    s.synchronize()
    return g
def csvout(file,rows):
    if not rows:return
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def measure(stage,case,gs,streams,tests,unit=1,replays=8):
    out=home/f'results{stage}';out.mkdir(exist_ok=True)
    rounds=int(os.environ.get('H11_ROUNDS','13'))
    assert rounds>=3
    labs=[x for x in dict.fromkeys(k[1] for k in tests) if all(tests[r,x]['bitdiff']==0 and (r,x) in gs for r in (0,1))]
    assert 'H10' in labs
    rng=random.Random(7411)
    rows=[]
    for i in range(rounds):
        rng.shuffle(labs)
        for label in labs:
            events=[]
            for r,s in enumerate(streams):
                with torch.cuda.device(r),torch.cuda.stream(s):
                    g=gs[r,label]
                    g.replay()
                    u,v=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    u.record()
                    for _ in range(replays):g.replay()
                    v.record()
                    events.append((u,v))
            for r,(u,v) in enumerate(events):
                v.synchronize()
                rows.append(dict(case=case,gpu=r+3,variant=label,rep=i,us=u.elapsed_time(v)*1000/(unit*replays)))
    summary=[]
    for (r,label),d in tests.items():
        vals=lambda name:{row['rep']:row['us'] for row in rows if row['variant']==name and row['gpu']==r+3}
        ref,cur=vals('H10'),vals(label)
        gain=[ref[i]-v for i,v in cur.items()]
        row=dict(case=case,gpu=r+3,variant=label,**d,us=round(st.median(cur.values()),6) if cur else '',
                 saving_us=round(st.median(gain),6) if gain else '',wins=sum(x>0 for x in gain),rounds=len(gain))
        summary.append(row);print(row,flush=True)
    csvout(out/(case+'-summary.csv'),summary)
    csvout(out/(case+'-timings.csv'),rows)
    return summary
