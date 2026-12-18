"""Profile each SM75 DSA score tile over the valid causal triangle."""
from batch.group import library,call
from pathlib import Path
import torch
import json

def shapes():
    torch.manual_seed(5167)
    rows=[]
    for n in (4096,8192,16384,32768,65536,131072,196608,262144):
        count=min(1024,2**25//n//16*16)
        query=torch.randn((count,4,128),device=0,dtype=torch.half)
        keys=torch.randn((n,128),device=0,dtype=torch.half)
        weight=torch.randn((count,4),device=0)
        ref=torch.zeros((count,n),device=0)
        tmp=torch.zeros_like(ref)
        first=n-count
        def compute(mode,dst):
            call(library('score').batch_score,mode,count,first,n,query,keys,weight,dst)
        compute(2,ref)
        times={}
        # Padded values do not participate in selection.
        ranges=torch.arange(count,device=0)
        future=ranges[None,:]>ranges[:,None]
        ref[:,first:].masked_fill_(future,0)
        for mode in (0,1,2,3):
            compute(mode,tmp)
            tmp[:,first:].masked_fill_(future,0)
            assert torch.equal(tmp,ref),(mode,n)
            start=torch.cuda.Event(enable_timing=True)
            stop=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):compute(mode,tmp)
            stop.record()
            stop.synchronize()
            times[mode]=round(start.elapsed_time(stop)*50,3)
        rows.append(dict(length=n,rows=count,us=times))
        print("score tiles",n,count,times,flush=True)
        del tmp,ref,keys,query
        Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2))
    return rows
