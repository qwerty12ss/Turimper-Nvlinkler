from pathlib import Path
import numpy as np,sys,json,os,time,statistics as st
import torch
from scale2 import Scales
here=Path(os.environ['eng'])
base=Path.home()/'.local/share/ai-models/qwen4-sm75-w2d-packs'
raw=Path(os.environ['p'])/'tp2-ncu-5-1214/control'
out=[]
for rank in range(2):
    torch.cuda.set_device(rank)
    assert '2080 Ti' in torch.cuda.get_device_name(rank)
    stream=torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    meta=json.loads((base/f'packed30-{rank}.json').read_text())
    codec=Scales(here,rank,meta,base/f'pack30-{rank}')
    for task in ('jsonedit','diffedit','last'):
        src=raw/f'sample-{task}-{rank}'
        ids=np.fromfile(src/'0',dtype='i4')
        fmt=np.fromfile(src/'2',dtype='i4')
        # Locate layer by checking real scales.
        spots=[i for i in codec.n if codec.n[i]==int(fmt.max()+1)]
        for l in spots:
            codec.decode(l)
            if np.array_equal(codec.s1[:codec.n[l]].view(torch.uint8).cpu().numpy().ravel(),np.fromfile(src/'11',dtype='u1')):break
        else:raise ValueError('archive for other layout')
        loc=fmt[np.unique(ids)]
        plan=torch.zeros((64,4),dtype=torch.int32,device='cuda')
        plan[:len(loc),1]=torch.tensor(loc,device='cuda')
        cnt=torch.tensor([len(loc)],device='cuda',dtype=torch.int32)
        codec.s1.zero_();codec.s2.zero_();codec.decode(l,plan,cnt)
        errs=0
        for sc,j in [(codec.s1,'11'),(codec.s2,'14')]:
            exp=np.fromfile(src/j,dtype='u1').reshape(codec.n[l],-1)
            exp[np.setdiff1d(np.arange(len(exp)),loc[loc>=0])]=0
            errs+=int((exp!=sc[:len(exp)].view(torch.uint8).cpu().numpy().reshape(exp.shape)).sum())
        assert not errs
        for mode in ('active','all'):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(38):
                    if mode=='active':codec.decode(l,plan,cnt)
                    else:codec.decode(l)
            ts=[]
            for rep in range(19):
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                a.record();graph.replay();b.record();b.synchronize();ts.append(a.elapsed_time(b))
            row=dict(rank=rank,task=task,layer=l,compared=len(loc),NVFP4=int((loc>=0).sum()),errors=errs,mode=mode,median_38_ms=st.median(ts[4:]),min_38_ms=min(ts[4:]))
            out.append(row);print(row,flush=True)
    del codec,graph
(Path(__file__).parent/'micro2.json').write_text(json.dumps(out,indent=2))
