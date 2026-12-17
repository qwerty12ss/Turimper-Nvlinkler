"""Exact projection + grouped input transform. Run through gate.py only."""
import os,subprocess,csv,json,random,statistics as S,hashlib,time,tempfile,sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.extend((str(D.parent),str(D.parent/'p13')))
import bench,benchtransport
def run(ref):
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,split13,distribution as dist,numpy as np,transport12
    import torch.nn.functional as F
    assert torch.cuda.device_count()==2
    raw=json.loads((D.parent/'splitproof.json').read_text())
    assert len(raw)==2 and all(r['trees']==[[[[[[0,1],2],3],4],5]] for r in raw)
    stats=[];times=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(1980+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            def diff(a,b):return (a.view(torch.int16)!=b.view(torch.int16)).sum()
            tests=[]
            for i in range(5):
                for name in ('attention_conv','mlp_conv'):
                    def load(key):
                        a=dist.tensor(dist.draft,f'layers.{i}.{name}.{key}')
                        return torch.from_numpy(dist.fp16(a)).view(torch.float16).cuda()
                    b=load('base_kernel')[0];w=load('kernel_projection.weight')
                    ws=[split13.pack(w,j) for j in range(3)]
                    tests.append((vals(8,2048),b,ws,name=='mlp_conv'))
            def batch(code):
                out=[]
                for x,b,ws,divide in tests:
                    if code<0:
                        d=F.linear(x,ws[0]).view(8,2,2,128)
                        if divide:h=transport12.prepare(x,b,d[:,0],6)
                        else:h=ref.dflash2_grouped_conv_impl(x,d[:,0],b,8,16,False)
                    else:h,d=split13.launch(code,x,ws[min(code//4,2)],b,divide)
                    out.extend((h,d))
                return out
            graph={};outputs={}
            for j in range(-1,16):
                batch(j)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):outputs[j]=batch(j)
                graph[j]=g
            stream.synchronize()
            errors=torch.zeros((16,4),device='cuda',dtype=torch.int64)
            count=0
            for it in range(48):
                for x,*_ in tests:
                    x.normal_().mul_(2**((it%21)-15))
                    if it%19==0:x.zero_();x[:,::32]=1.
                    if it%19==7:x.fill_(0.25)
                    if it%19==17:x.zero_()
                for g in graph.values():g.replay()
                refout=outputs[-1]
                for j in range(16):
                    for k,(a,b) in enumerate(zip(refout,outputs[j])):errors[j,k%4].add_(diff(a,b))
                count+=sum(x.numel() for x in refout)
            print('split13-bitdiff',rank,count,errors.cpu().tolist(),flush=True)
            errors=errors.sum(dim=1).cpu().tolist()
            for x,*_ in tests:x.normal_()
            for _ in range(8):
                for g in graph.values():g.replay()
            rounds=13;iters=24;events=[]
            rng=random.Random(921+rank)
            for pair in range(rounds):
                order=list(range(16));rng.shuffle(order)
                for j in order:
                    for current in ([-1,j] if rng.choice([False,True]) else [j,-1]):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graph[current];g.replay();a.record()
                        for _ in range(iters):g.replay()
                        b.record();events.append((pair,j,current,a,b))
            stream.synchronize()
            data={}
            for pair,j,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters
                times.append(dict(gpu=3+rank,pair=pair,variant=j,arm=current,us=us))
                data[pair,j,current]=us
            for j in range(16):
                ref_us=[data[it,j,-1] for it in range(rounds)]
                new_us=[data[it,j,j] for it in range(rounds)]
                delta=[a-b for a,b in zip(ref_us,new_us)]
                stats.append(dict(gpu=3+rank,variant=j,compared=count,bitdiff=errors[j],v6_us=S.median(ref_us),
                              new_us=S.median(new_us),saving_us=S.median(delta),wins=sum(x>0 for x in delta),pairs=rounds))
            print('split13-timing',rank,[(r['variant'],round(r['saving_us'],2),r['wins']) for r in stats if r['gpu']==3+rank],flush=True)
            del graph,outputs,tests
            bench.csvsave(D/'summary.csv',stats);bench.csvsave(D/'timings.csv',times)
    files=[D/n for n in ('split13.py','split13.cu','benchsplit.py','libsplit13.so','build.sh','summary.csv','timings.csv')]
    files.extend([D.parent/n for n in ('bench.py','benchtransport.py','splitproof.json','transport12.py','distribution.py','p13/p13.py','p13/p13.cu')])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        run(bench.module(Path(tmp),benchtransport.source()))
