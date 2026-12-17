"""Short local A/B for exact grouped residual transport H12T. Only from TP2 gate.py."""
import os,subprocess,csv,json,random,statistics as S,hashlib,tempfile
from pathlib import Path
import sys,importlib.util
D=Path(__file__).resolve().parent
sys.path.append(str(D.parent))
import bench
spec=importlib.util.spec_from_file_location('reference12',D.parent/'transport12.py')
old=importlib.util.module_from_spec(spec);sys.modules['reference12']=old;spec.loader.exec_module(old)
V=bench.LAB/'.build/site/vllm/model_executor/models'
src=[V/'qwen3_dflash2.py',V/'dflash2_sm75.py']
def source():
    a,b=[f.read_text() for f in src]
    return ('import torch, triton\nfrom triton import language as tl\n'
            + a[a.index('@triton.jit'):a.index('def dflash2_grouped_conv_fake(')]
            + b[b.index('@triton.jit'):b.index('def _block_size(')])
def run(ref):
    gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    vi=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert len(gpuids)==2 and (vi==','.join(gpuids) or vi=='3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,transport12
    assert torch.cuda.device_count()==2
    m,ts=[],[]
    nj=8
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(10124+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            inputs=[(vals(8,2048),vals(8,2048),vals(2,2048),vals(2,2,2048),vals(8,2,2,128),vals(8,2,2,128),
                     vals(2048),vals(2048),vals(8).abs().float()) for _ in range(5)]
            emb=vals(8,2048)
            def finish(j,x,b,d,s,r,w):
                if j>=0:return transport12.finish(x,b,d,s,r,w,j)
                if s is not None:
                    restored=torch.empty_like(x)
                    ref._sm75_restore_mlp_rows[(8,)](x,s,restored,2048,256.,2048,num_warps=8)
                    x=restored
                h=ref.dflash2_grouped_conv_impl(x,d,b,8,16,True)
                o=torch.empty_like(x)
                nr=torch.empty_like(h)
                ref._sm75_residual_norm[(8,)](o,nr,h,r,w,2048,1.e-6,256.,True,2048,num_warps=8)
                return o,nr
            def batch(j):
                r=emb
                if j==-2:
                    out=[]
                    for x,y,a,b,c,d,w,z,s in inputs:
                        h,r=old.finish(x,a,c[:,1],None,r,w,6)
                        p=old.prepare(h,b[0],d[:,0],6)
                        o,u=old.finish(y,b[1],d[:,1],s,r,z,6)
                        out.extend([h,r,p,o,u]);r=u
                    return out
                out=[]
                for x,y,a,b,c,d,w,z,s in inputs:
                    h,r=finish(j,x,a,c[:,1],None,r,w)
                    if j<0:p=ref.dflash2_grouped_conv_impl(h,d[:,0],b[0],8,16,False)/32.
                    else:p=transport12.prepare(h,b[0],d[:,0],j)
                    o,u=finish(j,y,b[1],d[:,1],s,r,z)
                    out.extend([h,r,p,o,u]);r=u
                return out
            graph={}
            outputs={}
            for j in range(-2,nj):
                batch(j);batch(j)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):outputs[j]=batch(j)
                graph[j]=g
            stream.synchronize()
            errors=torch.zeros((nj+1,5),device='cuda',dtype=torch.int64)
            count=0
            for it in range(72):
                emb.normal_()
                for x,y,a,b,c,d,w,z,s in inputs:
                    for mtx in (x,y,a,b,c,d,w,z):mtx.normal_()
                    # Include catastro­phic cancellation, small, and Tie/RNE inputs.
                    if it%17==0:x.zero_();y.zero_()
                    if it%17==6:x.fill_(1.);y.fill_(1.)
                    if it%17==7:c[:,1].zero_();a[1].copy_(-a[0]);x.fill_(1.)
                    s.copy_(torch.arange(8,device='cuda',dtype=torch.float32).add_(it).remainder_(10).exp2_())
                    x.mul_(2**((it%20)-12));y.mul_(2**((it%20)-12))
                for g in graph.values():g.replay()
                refout=outputs[-1]
                for j in range(nj+1):
                    for k,(a,b) in enumerate(zip(refout,outputs[j if j<nj else -2])):
                        if j<nj and k%5 in (1,4):
                            b=(b.to(torch.int32)<<16).view(torch.float32)
                        d=torch.int16 if a.element_size()==2 else torch.int32
                        errors[j,k%5].add_((a.view(d)!=b.view(d)).sum())
                count+=sum(x.numel() for x in refout)
            print('transport-bitdiff',rank,count,errors.cpu().tolist(),flush=True)
            errors=errors.sum(dim=1).cpu().tolist()
            assert errors[-1]==0
            graph[-1]=graph[-2]
            for _ in range(12):
                for g in graph.values():g.replay()
            rounds=13;iters=64;events=[]
            rng=random.Random(921+rank)
            for pair in range(rounds):
                order=list(range(nj));rng.shuffle(order)
                for j in order:
                    for current in ([-1,j] if rng.choice([False,True]) else [j,-1]):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graph[current]
                        g.replay();a.record()
                        for _ in range(iters):g.replay()
                        b.record();events.append((pair,j,current,a,b))
            stream.synchronize()
            data={}
            for pair,j,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters
                ts.append(dict(gpu=3+rank,pair=pair,variant=j,arm=current,us=us))
                data[pair,j,current]=us
            for j in range(nj):
                ref_us=[data[it,j,-1] for it in range(rounds)]
                new_us=[data[it,j,j] for it in range(rounds)]
                delta=[a-b for a,b in zip(ref_us,new_us)]
                m.append(dict(gpu=3+rank,variant=j,compared=count,bitdiff=errors[j],v6_us=S.median(ref_us),
                              new_us=S.median(new_us),saving_us=S.median(delta),wins=sum(x>0 for x in delta),pairs=rounds))
            print('transport-timing',rank,[(r['variant'],r['new_us'],r['saving_us']) for r in m if r['gpu']==3+rank],flush=True)
            del graph,outputs,inputs
    for name,rows in [('summary',m),('timings',ts)]:
        bench.csvsave(D/('transport-'+name+'.csv'),rows)
    files=[D/n for n in ('transport12.py','benchtransport.py','transport-summary.csv','transport-timings.csv')]+src+[D.parent/'bench.py']
    (D/'transport-verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        run(bench.module(Path(tmp),source()))
