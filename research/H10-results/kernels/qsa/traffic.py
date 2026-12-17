"""H10 isolated synthetic GPU microbenchmarks. Launch only under the lab GPU gate."""
from pathlib import Path
import argparse, os, sys, json, statistics, random, tempfile, datetime
import ctypes as C
import torch

here=Path(__file__).resolve().parent
src=here.parent.parent/'tp2-H9-final-1215'
sys.path.insert(0,str(here))
import qsa10 as h
P,I=C.c_void_p,C.c_int

def bind(file,func,ptrs,ints):
    fun=getattr(C.CDLL(str(src/file)),func)
    fun.argtypes=[P]*ptrs+[I]*ints+[P]
    fun.restype=I
    return fun

def run(fn,*args):
    code=fn(*(x.data_ptr() if torch.is_tensor(x) else x for x in args),torch.cuda.current_stream().cuda_stream)
    if code:raise RuntimeError(fn.__name__+' status '+str(code))

def check(x,y,label):
    if not torch.equal(x,y):
        bad=(x!=y).nonzero()
        idx=tuple(bad[0].tolist())
        raise RuntimeError(f'{label} {len(bad)} differing positions, first {idx} got {x[idx].item()} expected {y[idx].item()}')

def dump(path,report):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2))
    os.replace(tmp,path)

def med(a):
    s=sorted(a)
    return dict(p50_us=round(statistics.median(a),4),p95_us=round(s[int(.95*(len(s)-1))],4),
                min_us=round(s[0],4),mean_us=round(statistics.mean(a),4))

def timed(ops,iters,rounds):
    samples={name:[] for name in ops}
    rng=random.Random(1215)
    for f in ops.values():f()
    torch.cuda.synchronize()
    order=list(ops)
    for _ in range(rounds):
        rng.shuffle(order)
        for tag in order:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for i in range(iters):ops[tag]()
            b.record();b.synchronize()
            samples[tag].append(a.elapsed_time(b)*1000/iters)
    return {k:med(v) for k,v in samples.items()}

def prefill(device,rounds):
    score=bind('.build/libprefill.so','run_prefill',5,6)
    pick=bind('pre9.so','pre9',3,3)
    torch.manual_seed(7283+device)
    results=[]
    for width in (16384,32768,65536,131072):
        R=(64*1024**2)//(4*width)
        page=576
        pages=(width+page-1)//page
        q=torch.randn((R,4,128),dtype=torch.float16,device='cuda')
        k=torch.randn((pages,page,1,128),dtype=q.dtype,device='cuda')
        t=torch.randperm(pages,dtype=torch.int32,device='cuda').view(1,-1)
        v=width-(torch.arange(R,0,-1,dtype=torch.int32,device='cuda')//4)
        z=torch.full((R,width),-1.,device='cuda',dtype=torch.float32)
        ref=torch.empty((R,512),dtype=torch.int32,device='cuda')
        got=torch.empty_like(ref)
        meta=torch.empty((R,4),device='cuda',dtype=torch.int32)
        full=lambda:run(score,q,k,t,v,z,R,width,k.stride(0),page,1,2)
        choose=lambda:run(pick,z,v,ref,R,width,1)
        def original():full();choose()
        def coupled(mode):h.invoke(q,k,t,v,z,got,meta,mode)
        def direct():full();coupled(1)
        def fused():coupled(2)
        # Compare all stored FP32 bits before evaluating filtered selection.
        original()
        gold=z.clone();z.fill_(-1.)
        coupled(3)
        check(z.view(torch.int32),gold.view(torch.int32),'WMMA scores')
        del gold
        diagnostics={}
        for name,fn in [('onepass',direct),('stream',fused)]:
            fn();check(got,ref,name)
            rows=meta[:,1].cpu()
            diagnostics[name]={'rows':R,'mean_survivors':float(rows.float().mean()),
                'min_survivors':int(rows.min()),'max_survivors':int(rows.max()),
                'under':int((rows<512).sum()),'over':int((rows>2048).sum()),
                'replayed_rows':int(meta[:,3].sum())*(16 if name=='stream' else 1)}
        report=dict(width=width,device=device,rows=R,diff=0,diagnostics=diagnostics,
                    timings=timed(dict(h9=original,onepass=direct,stream=fused),4,rounds))
        # Trigger too-high and too-low cutoffs, many equal scores, zeros and
        # mask edges. The selector oracle is the H9 baseline on the same input.
        q[:16].zero_()
        q[16:32].fill_(1)
        v[:16]=v.new_tensor([0,1,3,4,5,511,512,513,575,576,577,2047,2048,2049,4095,4096])
        k[:max(1,pages//2)].zero_()
        original()
        direct();check(got,ref,'partial onepass')
        fused();check(got,ref,'partial stream')
        q.fill_(1)
        k.fill_(.25)
        original()
        direct();check(got,ref,'equal onepass')
        fused();check(got,ref,'equal stream')
        # Force under- and over-selection independently of scoring using sparse spikes.
        z.zero_()
        z[:,::11]=1
        z[::2,::2]=2
        choose();coupled(1);check(got,ref,'ties onepass')
        print(json.dumps(report),flush=True)
        results.append(report)
    return results

def merge_only(device,rounds):
    old=bind('shard.so','mergeShard',2,0)
    torch.manual_seed(777+device)
    results=[]
    for kind in ('random','ties','all-zero','extreme'):
        n=1024
        ids=torch.rand((8,n),device='cuda').argsort(dim=1).long()
        x=torch.rand((8,n),device='cuda',dtype=torch.float32)
        if kind=='ties':x=(x*8).floor()
        if kind=='all-zero':x.zero_()
        if kind=='extreme':x[:,0]=1e20
        pairs=(x.view(torch.int32).long()<<32) | (0xffffffff-ids)
        raw=torch.cat((pairs[:,:512],pairs[:,512:])).contiguous()
        gt=((0xffffffff-pairs.topk(512,dim=1).values)&0xffffffff).sort(dim=1).values.int()
        got=torch.empty_like(gt)
        ops={'h9':lambda:run(old,raw,got),'hist':lambda:h.join(raw[:8],raw[8:],got,1),
             'cub':lambda:h.join(raw[:8],raw[8:],got,0)}
        for name,fn in ops.items():
            fn();check(got,gt,'join '+name+' '+kind)
        graphs={}
        for name,fn in ops.items():
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                for i in range(32):fn()
            graphs[name]=graph
        t=timed({key:obj.replay for key,obj in graphs.items()},3,rounds)
        for item in t.values():
            for metric in item:item[metric]=round(item[metric]/32,4)
        report=dict(device=device,kind=kind,diff=0,timings=t)
        print(json.dumps(report),flush=True)
        results.append(report)
    return results


def pair_work(rank,args,dist):
    # No host-side timing. Each rank records and compares its own durations.
    group=dist.group.WORLD
    streams=torch.cuda.current_stream()
    old=bind('shard.so','mergeShard',2,0)
    shscore=bind('shard.so','run_page',5,8)
    shselect=bind('shard.so','selectShard',4,3)
    bscore=bind('.build/libpaged.so','run_page',5,7)
    bselect=bind('ready.so','ready75',4,1)
    link=h.SymmetricLink(group) if not args.no_peer else None
    local=link.buf if link else torch.empty((8,512),dtype=torch.int64,device='cuda')
    g=torch.empty((16,512),dtype=torch.int64,device='cuda')
    chosen=torch.empty((8,512),dtype=torch.int32,device='cuda')
    def gather():dist.all_gather_into_tensor(g,local,group=group)
    def baseline():gather();run(old,g,chosen)
    def hist():gather();h.join(g[:8],g[8:],chosen,1)
    choices={'h9':baseline,'hist':hist}
    if link:
        choices.update(peercub=lambda:link.merge(chosen,0),peerhist=lambda:link.merge(chosen,1))
    # Verify generation reuse and ordering when the input changes every time.
    for epoch in range(12):
        ids=(torch.arange(1024,dtype=torch.int64,device='cuda')*537+epoch)%1024
        scores=(ids%7).float() if epoch%2==0 else torch.zeros(1024,device='cuda')
        scores[::37]+=epoch
        keys=(scores.view(torch.int32).long()<<32) | (0xffffffff-ids)
        local.copy_(keys[rank*512:rank*512+512].expand(8,-1))
        gt=((0xffffffff-keys.topk(512).values)&0xffffffff).sort().values.int().expand(8,-1)
        for tag,fn in choices.items():
            fn()
            check(chosen,gt,f'pair {rank} epoch {epoch} {tag}')
    dist.barrier(device_ids=[rank])
    reports=[]
    # This B/S micrograph isolates page scoring + exact selection / exchange
    # and excludes the shared tree-overlay phase and the rest of the model.
    page=576
    pages=((546816//4)+page-1)//page
    torch.manual_seed(1215)
    q=torch.randn((8,4,128),dtype=torch.float16,device='cuda')
    k=torch.randn((pages,page,1,128),dtype=q.dtype,device='cuda')
    t=torch.randperm(pages,dtype=torch.int32,device='cuda').view(1,-1)
    v=torch.zeros(8,dtype=torch.int32,device='cuda')
    w=torch.zeros(1048576,dtype=torch.uint8,device='cuda')
    z=torch.empty((8,pages*page),dtype=torch.float32,device='cuda')
    part=torch.empty((8,((pages+1)//2)*page),dtype=z.dtype,device='cuda')
    # Make the generated inputs identical even across CUDA RNG implementations.
    for tensor in (q,k,t):dist.broadcast(tensor,src=0)
    def full_b():
        w[:128].zero_()
        run(bscore,q,k,t,v,z,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,1,0)
        run(bselect,z,v,chosen,w,z.shape[1])
    def full_s(fn):
        w[:128].zero_()
        run(shscore,q,k,t,v,part,part.shape[1],q.stride(0),q.stride(1),k.stride(0),page,1,0,rank)
        run(shselect,part,v,local,w,part.shape[1],rank,page)
        fn()
    # Record one operation per CUDA graph, then replay an equal number on
    # both devices. A PyTorch distributed NCCL group must be warmed up first.
    bench_ops={'B':full_b}
    for key,fn in choices.items():
        bench_ops['S_'+key]=lambda fn=fn: full_s(fn)
    bench_ops.update({'join_'+key:fn for key,fn in choices.items()})
    v.fill_(131072)
    for _ in range(4):
        for fn in bench_ops.values():fn()
    torch.cuda.synchronize()
    graphs={}
    for key,fn in bench_ops.items():
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=streams):
            for _ in range(8):fn()
        graphs[key]=graph
    for length in (128,256,320,352,384,416,448,512):
        v.copy_(length*256-torch.arange(7,-1,-1,dtype=torch.int32,device='cuda')//4)
        full_b()
        gt=chosen.clone()
        for key,graph in graphs.items():
            graph.replay();check(chosen,gt,'pair graph '+key+' '+str(length))
        rng=random.Random(length)
        times={k:[] for k in graphs}
        for rep in range(args.rounds):
            order=list(graphs)
            rng.shuffle(order)
            for key in order:
                # The start barrier is outside the graph and outside the events.
                start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                dist.barrier(device_ids=[rank],async_op=True).wait()
                start.record()
                graphs[key].replay()
                stop.record()
                stop.synchronize()
                times[key].append(start.elapsed_time(stop)*1000/8)
        row=dict(rank=rank,context_k=length,diff=0,timings={key:med(vals) for key,vals in times.items()})
        print(json.dumps(row),flush=True)
        reports.append(row)
    import time
    periods=[]
    for key in ('B','S_h9','S_hist','S_peercub','S_peerhist','join_h9','join_peerhist'):
        if key not in graphs:continue
        n=2200 if key[0]!='j' else 9600
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize()
        a=time.time()
        for ii in range(n):graphs[key].replay()
        torch.cuda.synchronize()
        b=time.time()
        check(chosen,gt,key+' continuous')
        periods.append(dict(name=key,n=8*n,rank=rank,start=a,end=b))
    dump(args.output.with_suffix(f'.intervals{rank}.json'),periods)
    dist.barrier(device_ids=[rank])
    return reports

def pair_rank(rank,args,init):
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',init_method=init,rank=rank,world_size=2,timeout=datetime.timedelta(seconds=90))
    with torch.cuda.stream(torch.cuda.Stream(device=rank)):
        data=pair_work(rank,args,dist)
        dump(args.output.with_suffix(f'.tp{rank}.json'),data)
    dist.destroy_process_group()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['6','7'],required=True)
    parser.add_argument('--device',type=int,choices=[0,1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rounds',type=int,default=9)
    parser.add_argument('--pair',action='store_true',help='Stage 7, NCCL + both GPUs under gate')
    parser.add_argument('--no-peer',action='store_true',help='Pair without symmetric IPC')
    args=parser.parse_args()
    args.output=args.output.resolve()
    rows={}
    if args.pair:
        assert args.stage=='7' and torch.cuda.device_count()==2 and args.output.suffix=='.json'
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory(dir=here) as tmp:
            mp.spawn(pair_rank,nprocs=2,args=(args,(Path(tmp)/'nccl.init').as_uri()),join=True)
        for rank in [0,1]:
            rows[str(rank)]=json.loads(args.output.with_suffix(f'.tp{rank}.json').read_text())
        dump(args.output,rows)
        return
    for device in ([args.device] if args.device is not None else [0,1]):
        torch.cuda.set_device(device)
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            rows[str(device)]=(prefill if args.stage=='6' else merge_only)(device,args.rounds)
        dump(args.output,rows)

if __name__=='__main__':main()

