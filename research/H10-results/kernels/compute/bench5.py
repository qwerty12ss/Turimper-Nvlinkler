"""H10 GDN, real BF16 checkpoint shards, H9 FP16 layout, previous layer-20 x inputs."""
from micro import *
from h10_gdn5 import lib,Op,methods
import numpy as np
import struct
import re
import hashlib

OUT=here/'results5'
root=Path(os.environ.get('H10_FP8_ROOT',str(Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8')))
meta=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
prefix='model.language_model.layers.'
layers=sorted(int(name[len(prefix):].split('.')[0]) for name in meta
              if name.startswith(prefix) and name.endswith('.linear_attn.out_proj.weight'))
assert len(layers)==30
headers={}
def raw(name):
    file=root/meta[name]
    if file not in headers:
        with file.open('rb') as f:
            length=struct.unpack('<Q',f.read(8))[0]
            headers[file]=json.loads(f.read(length)),8+length
    data,start=headers[file]
    item=data[name]
    assert item['dtype']=='BF16'
    return np.memmap(file,dtype='<u2',mode='r',offset=start+item['data_offsets'][0],shape=tuple(item['shape']))
with np.errstate(over='ignore',invalid='ignore'):
    lookup=(np.arange(65536,dtype=np.uint32)<<16).view(np.float32).astype(np.float16)
def weight(l,r,op):
    pref=prefix+str(l)+'.linear_attn.'
    if op=='out':
        a=raw(pref+'out_proj.weight')[:,r*2048:(r+1)*2048]
    else:
        q,k,v=np.split(raw(pref+'in_proj_qkv.weight'),(2048,4096))
        z=raw(pref+'in_proj_z.weight')
        a=np.concatenate([np.split(i,2)[r] for i in [q,k,v,z]])
    w=torch.from_numpy(lookup[a]).contiguous()
    assert w.shape==((2048 if op=='out' else 6144),2048)
    return w.cuda()
def load_x(r):
    # Recorded MoE activations of compatible shape. Not a recording of the GDN path.
    paths=[perf/f'tp2-ncu-5-1214/control/sample-{tag}-{r}/4' for tag in ('jsonedit','diffedit','last')]
    return [torch.from_numpy(np.fromfile(p,dtype='<f2').reshape(8,2048)).cuda() for p in paths]
def test(op):
    n=2048 if op=='out' else 6144
    streams=[torch.cuda.Stream(device=r) for r in range(2)]
    weights={};xs={};handles={};confs={};refs={}
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            handles[r]=lib.create5(n)
            if not handles[r]:raise RuntimeError('cuBLASLt descriptor failed')
            confs[r]=methods(handles[r])
            xs[r]=load_x(r)
            weights[r]=[weight(l,r,op) for l in layers]
            refs[r]=[torch.stack([torch.nn.functional.linear(x,w) for w in weights[r]]) for x in xs[r]]
            s.synchronize()
            assert all(y.isfinite().all() for y in refs[r])
    options=['H9']+sorted(k for k in confs[0] if confs[0][k]==confs[1].get(k))
    print(op,'candidates',len(options),'Lt',lib.version5(),flush=True)
    records={};graphs={};buffers={};ops={};eligible=[]
    for label in options:
        passed=True
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                o=ops[r,label]=Op(n,confs[r][label],handles[r]) if label!='H9' else None
                out=buffers[r,label]=torch.full_like(refs[r][0],float('nan'))
                def run(i):
                    x=xs[r][i]
                    for w,y in zip(weights[r],out.unbind()):
                        if o is None:torch.mm(x,w.T,out=y)
                        else:o.execute(x,w,y)
                diff=0
                for i in range(len(xs[r])):
                    run(i)
                    diff+=int((out.view(torch.int16)!=refs[r][i].view(torch.int16)).sum())
                if diff==0:
                    g=graphs[r,label]=graph(s,lambda:run(0),1)
                    diff+=int((out.view(torch.int16)!=refs[r][0].view(torch.int16)).sum())
                if label=='H9':assert diff==0
                if diff:passed=False
                records[r,label]=dict(op=op,gpu=r+3,variant=label,bitdiff=diff,
                     layers=len(layers),inputs=3,workspace=confs[r].get(label,{}).get('workspace',0),
                     us='',gain_us='',wins='',weight_GBs='')
        if passed:eligible.append(label)
        print(op,label,'diff',records[0,label]['bitdiff'],records[1,label]['bitdiff'],flush=True)
    trials=timing(streams,graphs,eligible,len(layers),repeats=max(4,REPEATS//2))
    scores={}
    for label in eligible:
        result=[]
        for r in (0,1):
            us,delta,wins=stats(trials,r+3,label)
            result.append((delta,wins))
            records[r,label].update(us=round(us,5),gain_us=round(delta,5),wins=round(wins,4),
                                     weight_GBs=round(2*n*2048/us/1000,3))
        if min(d for d,w in result)>.25 and min(w for d,w in result)>=.65:
            scores[label]=min(d for d,w in result)
    winner=max(scores,key=scores.get,default='H9')
    print(op,'selected',winner,'wins',scores,flush=True)
    graphs.clear()
    for r in (0,1):
        with torch.cuda.device(r):
            torch.cuda.synchronize()
            lib.close5(handles[r])
    return list(records.values()),[dict(op=op,**t) for t in trials],dict(selected=winner,scores=scores,candidates=confs[0])

def main():
    devices();OUT.mkdir(exist_ok=True)
    (OUT/'choice.json').unlink(missing_ok=True)
    rows=[];times=[];choice={}
    for op in ('out','qkvz'):
        z,t,c=test(op);rows+=z;times+=t;choice[op]=c
        write(OUT/'results.csv',rows);write(OUT/'samples.csv',times)
    dump(OUT/'choice.json',choice)

if __name__=='__main__':main()
