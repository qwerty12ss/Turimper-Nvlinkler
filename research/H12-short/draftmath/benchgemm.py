"""Short direct HMMA A/B on DFlash2 K7 local projections. Use via gate.py only."""
import os,subprocess,csv,json,random,statistics as S,hashlib,time
from pathlib import Path
import bench
D=Path(__file__).resolve().parent
V=bench.LAB/'.build/site/vllm/model_executor'
shapes=[('conv',512,2048,5,10),('qkv',1280,2048,3,6),('o',2048,1024,3,5),
        ('gate_up',6144,2048,2,5),('down',2048,3072,2,5),('fc',2048,10240,2,1)]
def run():
    gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    vi=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert len(gpuids)==2 and (vi==','.join(gpuids) or vi=='3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,gemm12 as g
    assert torch.cuda.device_count()==2
    print('torch',torch.__version__,torch.version.cuda,torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,flush=True)
    splitrows=[];summary=[];ts=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(82167+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            def diff(a,b):
                return (a.view(torch.int16)!=b.view(torch.int16)).sum()
            # Reconstruct the cuBLAS WMMA split-K order using fingerprints.
            x=vals(8,2048);w=vals(512,2048)
            h=torch.nn.functional.linear(x,w)
            candidates=[]
            for size in [344,352,384,336,320,-8,-16,-32,-64,-128,-2048,-4096,-8192,-16384,-32768]:
                p=g.parts(size,x,w)
                for mode in range(24):
                    y=g.finish(mode,p)
                    candidates.append((size,mode,diff(h,y)))
            errors=torch.stack([r[-1] for r in candidates]).cpu().tolist()
            hits=[]
            for (size,mode,_),count in zip(candidates,errors):
                r=dict(gpu=3+rank,size=size,mode=mode,bitdiff=count,compared=h.numel())
                splitrows.append(r)
                if count==0:hits.append(r)
            for it in range(20):
                x.normal_().mul_(2**((it%20)-12));w.normal_()
                h=torch.nn.functional.linear(x,w)
                for r in hits:
                    y=g.finish(r['mode'],g.parts(r['size'],x,w))
                    r['bitdiff']+=int(diff(h,y));r['compared']+=h.numel()
            print('split',3+rank,'verified',[(r['size'],r['mode']) for r in hits if not r['bitdiff']],
                  'min mismatch',min(errors),flush=True)
            bench.csvsave(D/'gemm-splits.csv',splitrows)
            for label,n,k,copies,layers in shapes:
                t0=time.monotonic()
                xs=[vals(8,k) for _ in range(copies)]
                weights=[vals(n,k) for _ in xs]
                ws=[[g.pack(w,fmt) for w in weights] for fmt in range(3)]
                for fmt in range(3):assert torch.equal(g.unpack(ws[fmt][0],fmt),weights[0])
                def batch(j):
                    if j==-1:return [torch.nn.functional.linear(x,w) for x,w in zip(xs,weights)]
                    return [g.launch(j,x,w) for x,w in zip(xs,ws[g.style(j)])]
                graphs={};outs={}
                for j in range(-1,16):
                    batch(j)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):outs[j]=batch(j)
                    graphs[j]=graph
                stream.synchronize()
                errors=torch.zeros(16,device='cuda',dtype=torch.int64)
                count=0
                for it in range(18):
                    for x in xs:
                        x.normal_().mul_(2**((it%20)-12))
                        if it==3:x.zero_();x[:,::32]=1.
                        if it==7:x.fill_(0.25)
                    for graph in graphs.values():graph.replay()
                    for j in range(16):
                        for a,b in zip(outs[-1],outs[j]):errors[j].add_(diff(a,b))
                    count+=n*8*copies
                errors=errors.cpu().tolist()
                for x in xs:x.normal_()
                for _ in range(4):
                    for graph in graphs.values():graph.replay()
                eligible=[j for j in range(16) if errors[j]==0]
                print('gemm',3+rank,label,'exact',eligible,'min bitdiff',min(errors),'of',count,flush=True)
                def timing(eligible,rounds,iters,stage):
                    events=[];rng=random.Random(921+rank)
                    for pair in range(rounds):
                        order=list(eligible);rng.shuffle(order)
                        for j in order:
                            for current in ([-1,j] if rng.choice([False,True]) else [j,-1]):
                                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                                graph=graphs[current]
                                graph.replay();a.record()
                                for _ in range(iters):graph.replay()
                                b.record();events.append((pair,j,current,a,b))
                    stream.synchronize()
                    data={}
                    for pair,j,current,a,b in events:
                        us=1000*a.elapsed_time(b)/iters/copies
                        ts.append(dict(gpu=3+rank,label=label,stage=stage,pair=pair,variant=j,arm=current,us=us))
                        data[pair,j,current]=us
                    rows=[]
                    for j in eligible:
                        old=[data[it,j,-1] for it in range(rounds)]
                        new=[data[it,j,j] for it in range(rounds)]
                        delta=[a-b for a,b in zip(old,new)]
                        rows.append(dict(gpu=3+rank,label=label,n=n,k=k,layers=layers,stage=stage,
                                         variant=j,format=g.style(j),compared=count,bitdiff=errors[j],h11k_us=S.median(old),
                                         new_us=S.median(new),saving_us=S.median(delta),wins=sum(x>0 for x in delta),pairs=rounds))
                    return sorted(rows,key=lambda r:-r['saving_us'])
                # Record possible slowdowns even on incorrect variants.
                initial=timing(range(16),5,7,'screen')
                summary.extend(initial)
                probes=[r['variant'] for r in initial if r['variant'] in eligible and r['saving_us']>0.0]
                winners=timing(probes[:5],13,16,'paired')
                summary.extend(winners)
                print('project',3+rank,label,'screen',[(j['variant'],round(j['saving_us'],2)) for j in initial[:3]],
                      'paired',[(j['variant'],round(j['saving_us'],2)) for j in winners],
                      'seconds',round(time.monotonic()-t0,1),flush=True)
                bench.csvsave(D/'gemm-summary.csv',summary)
                bench.csvsave(D/'gemm-timings.csv',ts)
                del weights,ws,xs,graphs,outs
    files=[D/n for n in ('gemm12.py','gemm12.cu','buildgemm.sh','libgemm12.so','benchgemm.py','bench.py','gemm-summary.csv','gemm-timings.csv','gemm-splits.csv')]
    files.extend([V/'layers/linear.py',V/'layers/utils.py'])
    (D/'gemm-verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':run()
