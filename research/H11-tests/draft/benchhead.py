"""Replay both real GPU heads in the H11 lab environment; run ONLY during an assigned GPU window."""
from pathlib import Path
import os,sys,statistics,csv,argparse
import numpy as np
P=Path(__file__).parent
def bench(a):
    visible=os.getenv('CUDA_VISIBLE_DEVICES','')
    if visible!='3,4':
        sys.path.insert(0,str(Path('../..').resolve()))
        from run_local_probe import GPUS
        assert visible==','.join(GPUS)
    import torch
    assert torch.cuda.device_count()==2 and a.rank in [0,1]
    import torch, head11
    torch.cuda.set_device(a.rank)
    from vllm.model_executor.layers.logits_processor import _topk
    assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
    d=torch.device('cuda',a.rank)
    def gpu(x):
        return torch.as_tensor(np.asarray(x).copy(),device=d)
    def measure(f):
        for j in range(5):f()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        # Repeated replays of a single-step graph, all shape-static.
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()): out=f()
        for j in range(4):graph.replay()
        ms=[]
        for j in range(13):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(12):graph.replay()
            end.record();end.synchronize()
            ms.append(start.elapsed_time(end)*1000/12)
        return round(statistics.median(ms),3),round(float(np.quantile(ms,.90)),3)
    weight=np.memmap(a.traces/f'w{a.rank}.f16',dtype=np.float16,mode='r',shape=(124160,2048))
    tasks=[]
    for f in sorted(a.traces.glob('*/trace.raw')):
        p=f.parent
        r=np.memmap(f,dtype=np.int32,mode='r').reshape(-1,2169)
        h=np.memmap(p/'hidden.f16',dtype=np.float16,mode='r').reshape(-1,7,2048)
        m=np.memmap(p/f'map{a.rank}.i32',dtype=np.int32,mode='r').reshape(-1,24576)
        assert len(h)==len(r) and len(m)==(len(h)+31)//32
        tasks.append((p.name.split('-')[0],r,h,m))
    assert tasks
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream(device=d)):
        _,r,h,m=tasks[0]
        ids=gpu(m[0]);w=gpu(weight[m[0]]);x=gpu(h[0]);slots=torch.arange(512,device=d,dtype=torch.int32)
        obj=head11.Coarse(w,ids)
        from torch.nn.functional import linear
        # Exact integer check on 8 complete 8-column fragments.
        idx=np.r_[0:16,128:144,12288:12304,24560:24576]
        def quant(z):
            v=z.float()
            s=v.abs().amax(dim=1,keepdim=True)/127
            s=torch.where(s==0,torch.ones_like(s),s)
            return (v*(1./s)).round().clamp(-127,127).int().cpu().numpy(),s.cpu().numpy()
        xx,xs=quant(x);qq,qs=quant(w[idx]);ref=(xx@qq.T)*xs*qs.T
        for tile in (1,2,4,8):
            obj.tile=tile
            got=obj.coarse(x)[:,idx].float().cpu().numpy()
            err=float(np.max(abs(got-ref)/np.maximum(1,abs(ref))))
            print('IMMA test',a.rank,tile,round(err,6),flush=True)
            assert np.isfinite(got).all() and err<.003
        # Trigger an actual mutation and ensure the subset update matches a full repack.
        ids[:2]=ids[:2].flip(0);w[:2]=w[:2].flip(0)
        obj.refresh(slots)
        qcheck=obj.q.clone()
        obj.refresh()
        assert torch.equal(obj.old,ids) and torch.equal(qcheck,obj.q)
        del qcheck
        ids[:2]=ids[:2].flip(0);w[:2]=w[:2].flip(0);obj.refresh(slots)
        timings=[]
        def record(name,fn):
            med,p90=measure(fn)
            row=dict(rank=a.rank,name=name,median_us=med,p90_us=p90)
            print(row,flush=True)
            timings.append(row)
            return med
        record('base_head',lambda:linear(x,w))
        base=record('base_head_top16',lambda:_topk(linear(x,w),16))
        record('refresh_unchanged',lambda:obj.refresh(slots))
        choice=[]
        for tile in (1,2,4,8):
            obj.tile=tile
            choice.append((record(f'int8_tile{tile}',lambda:obj.coarse(x)),tile))
        obj.tile=min(choice)[1]
        for c in (32,64,128):
            obj.budget=c
            def pipeline():
                obj.refresh(slots)
                return _topk(obj.compute(x),16)
            record(f'tile{obj.tile}_c{c}_rescore_top16_refresh',pipeline)
        def save(file,rows):
            with file.open('w') as fp:
                w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        save(P/f'head-timing{a.rank}.csv',timings)
        # Reconstruct each recorded shortlist every 32 windows. Compare with
        # local dense FP16 and check the global IDs observed in the trace.
        matrix=gpu(weight)
        checks=[]
        for name,r,h,m in tasks:
            infos={c:dict(rank=a.rank,task=name,tile=obj.tile,k=c,windows=0,rows=0,ordered_equal=0,
                      set_equal=0,refine_bit_exact_rows=0,coarse_includes_all=0,
                      actual_ids_on_rank=0,actual_in_base=0,actual_in_fine=0) for c in (32,64,128)}
            for step,row in enumerate(m):
                ids.copy_(gpu(row))
                w.copy_(matrix.index_select(0,ids))
                obj.refresh()
                x.copy_(gpu(h[step*32]))
                orig,ix=_topk(linear(x,w),16)
                ori=ix.cpu().numpy()
                actual=r[step*32,:112].reshape(7,16)-124160*a.rank
                owned=(actual>=0)&(actual<124160)
                def count_coverage(chosen):
                    return int(((actual[:,:,None]==row[chosen][:,None,:]).any(axis=2)&owned).sum())
                for c,z in infos.items():
                    obj.budget=c
                    _,coarse=_topk(obj.coarse(x),c)
                    val,fine=_topk(obj.compute(x),16)
                    f=fine.cpu().numpy()
                    z['windows']+=1;z['rows']+=7
                    z['ordered_equal']+=int((ori==f).all(1).sum())
                    z['set_equal']+=int((np.sort(ori,axis=1)==np.sort(f,axis=1)).all(1).sum())
                    z['refine_bit_exact_rows']+=int(((orig.view(torch.int16)==val.view(torch.int16))&(ix==fine)).all(1).sum())
                    z['coarse_includes_all']+=int((ori[:,:,None]==coarse.cpu().numpy()[:,None,:]).any(2).all(1).sum())
                    z['actual_ids_on_rank']+=int(owned.sum());z['actual_in_base']+=count_coverage(ori);z['actual_in_fine']+=count_coverage(f)
            checks.extend(infos.values())
            print(name,infos[64],flush=True)
        save(P/f'head-parity{a.rank}.csv',checks)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('traces',type=Path);arg.add_argument('rank',type=int,nargs='?',default=-1)
    opts=arg.parse_args()
    for r in ([opts.rank] if opts.rank!=-1 else [0,1]):
        opts.rank=r;bench(opts)

