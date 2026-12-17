"""Short direct HMMA A/B on DFlash2 K7 local projections. Use via gate.py only."""
import os,subprocess,csv,json,random,statistics as S,hashlib,time
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import bench
V=bench.LAB/'.build/site/vllm/model_executor'
shapes=[('qkv',1280,2048,3,6),('o',2048,1024,3,5),
        ('gate_up',6144,2048,2,5),('down',2048,3072,2,5),('fc',2048,10240,1,1),
        ('head',24576,2048,1,1)]
def weight(label,i,rank):
    import numpy as np, distribution as d, torch
    def draft(part):
        return d.tensor(d.draft,f'layers.{i}.{part}.weight')
    def half(a,axis=0):
        return np.split(a,2,axis=axis)[rank]
    if label=='qkv':
        a=np.concatenate([half(draft('self_attn.'+letter+'_proj')) for letter in 'qkv'])
    elif label=='o':a=half(draft('self_attn.o_proj'),1)
    elif label=='gate_up':
        a=np.concatenate([half(draft('mlp.'+part+'_proj')) for part in ('gate','up')])
    elif label=='down':a=half(draft('mlp.down_proj'),1)
    elif label=='fc':a=d.tensor(d.draft,'fc.weight')
    elif label=='head':
        ids=np.sort(np.fromfile(bench.LAB/f'map{rank}.bin','<i4')[:24576])+rank*124160
        a=d.tensor(d.target,'lm_head.weight')[ids]
    else:raise ValueError(label)
    return torch.from_numpy(d.fp16(np.ascontiguousarray(a))).view(torch.float16).cuda()
def run():
    gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    vi=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert len(gpuids)==2 and (vi==','.join(gpuids) or vi=='3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,p13 as g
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
            for label,n,k,copies,layers in shapes:
                t0=time.monotonic()
                rows=7 if label=='head' else 8
                xs=[vals(rows,k) for _ in range(copies)]
                weights=[weight(label,i,rank) for i in range(copies)]
                assert all(w.shape==(n,k) and w.is_contiguous() for w in weights)
                ws=[g.pack(w) for w in weights]
                for w,z in zip(weights,ws):
                    assert torch.equal(g.unpack(z).view(torch.int16),w.view(torch.int16))
                def batch(j):
                    if j==-1:return [torch.nn.functional.linear(x,w) for x,w in zip(xs,weights)]
                    return [g.launch(j,x,w) for x,w in zip(xs,ws)]
                graphs={};outs={}
                for j in range(-1,8):
                    batch(j)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):outs[j]=batch(j)
                    graphs[j]=graph
                stream.synchronize()
                errors=torch.zeros(8,device='cuda',dtype=torch.int64)
                count=0
                for it in range(24):
                    for x in xs:
                        x.normal_().mul_(2**((it%23)-15))
                        if it==3:x.zero_();x[:,::32]=1.
                        if it==7:x.fill_(0.25)
                    for graph in graphs.values():graph.replay()
                    for j in range(8):
                        for a,b in zip(outs[-1],outs[j]):errors[j].add_(diff(a,b))
                    count+=n*rows*copies
                errors=errors.cpu().tolist()
                for x in xs:x.normal_()
                for _ in range(4):
                    for graph in graphs.values():graph.replay()
                eligible=[j for j in range(8) if errors[j]==0]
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
                                         variant=j,format=13,compared=count,bitdiff=errors[j],h11k_us=S.median(old),
                                         new_us=S.median(new),saving_us=S.median(delta),wins=sum(x>0 for x in delta),pairs=rounds))
                    return sorted(rows,key=lambda r:-r['saving_us'])
                # Record possible slowdowns even on incorrect variants.
                initial=timing(range(8),5,7,'screen')
                summary.extend(initial)
                probes=[r['variant'] for r in initial if r['variant'] in eligible and r['saving_us']>0.0]
                winners=timing(probes[:4],11,10,'paired')
                summary.extend(winners)
                print('project',3+rank,label,'screen',[(j['variant'],round(j['saving_us'],2)) for j in initial[:3]],
                      'paired',[(j['variant'],round(j['saving_us'],2)) for j in winners],
                      'seconds',round(time.monotonic()-t0,1),flush=True)
                bench.csvsave(D/'summary.csv',summary)
                bench.csvsave(D/'timings.csv',ts)
                del weights,ws,xs,graphs,outs
    files=[D/n for n in ('p13.py','p13.cu','build.sh','libp13.so','bench13.py','summary.csv','timings.csv')]
    files.extend([D.parent/'distribution.py',D.parent/'bench.py',V/'layers/linear.py',V/'layers/utils.py'])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':run()
