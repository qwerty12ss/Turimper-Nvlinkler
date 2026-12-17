"""DFlash2 exact per-head RMSNorm + NeoX preparation. Only inside TP2 gate.py."""
import os,subprocess,csv,json,random,statistics as S,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
LAB=D.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H11-H11K-engine-1216'
V=LAB/'.build/site/vllm'
def run():
    gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    vi=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert len(gpuids)==2 and (vi==','.join(gpuids) or vi=='3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,rope12
    torch.ops.load_library(str(V/'_C_stable_libtorch.abi3.so'))
    ops=torch.ops._C
    assert torch.cuda.device_count()==2
    m=[]
    ts=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(10124+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            inputs=[(vals(8,1280),vals(128),vals(128)) for _ in range(5)]
            pos=torch.arange(131072,131080,device='cuda',dtype=torch.int64)
            table=vals(524400,128).clamp_(-1.,1.)
            outs=[(vals(8,1024),vals(8,128)) for _ in range(6)]
            def call(j,i):
                a,qw,kw=inputs[i]
                q,k=outs[i] if j==-1 else outs[5]
                if j<0:
                    ops.rms_norm(q.view(8,8,128),a[:,:1024].view(8,8,128),qw,1.e-6)
                    ops.rms_norm(k.view(8,1,128),a[:,1024:1152].view(8,1,128),kw,1.e-6)
                    ops.rotary_embedding(pos,q,k,128,table,True)
                else:rope12.launch(j,a,qw,kw,table,pos,q,k,1.e-6)
                return q,k
            errors=[0]*6
            count=0
            for it in range(128):
                i=it%5
                t=inputs[i][0]
                t.normal_()
                if it%17==0:t.zero_()
                if it%17==6:t.fill_(1.)
                t.mul_(2**((it%20)-12))
                pos.copy_(torch.arange(8,device='cuda',dtype=torch.int64)+[131072,262144,524288][it%3]+it%16)
                q,k=call(-1,i)
                for j in range(6):
                    x,y=call(j,i)
                    errors[j]+=int(((q.view(torch.int16)!=x.view(torch.int16)).sum()+(k.view(torch.int16)!=y.view(torch.int16)).sum()).item())
                count+=q.numel()+k.numel()
            print('rope-bitdiff',rank,count,errors,flush=True)
            graphs={}
            for i in range(5):inputs[i][0].normal_()
            for j in range(-1,6):
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    for i in range(5):call(j,i)
                graphs[j]=g
            for _ in range(24):
                for g in graphs.values():g.replay()
            rounds=17; iters=100;events=[]
            rng=random.Random(921+rank)
            for pair in range(rounds):
                order=list(range(6));rng.shuffle(order)
                for j in order:
                    for current in ([-1,j] if rng.choice([False,True]) else [j,-1]):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graphs[current]
                        g.replay()
                        a.record()
                        for _ in range(iters):g.replay()
                        b.record()
                        events.append((pair,j,current,a,b))
            stream.synchronize()
            data={}
            for pair,j,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters
                ts.append(dict(gpu=3+rank,pair=pair,variant=j,arm=current,us=us))
                data[pair,j,current]=us
            for j in range(6):
                ref=[data[it,j,-1] for it in range(rounds)]
                new=[data[it,j,j] for it in range(rounds)]
                delta=[a-b for a,b in zip(ref,new)]
                m.append(dict(gpu=3+rank,variant=j,compared=count,bitdiff=errors[j],h11k_us=S.median(ref),
                              new_us=S.median(new),saving_us=S.median(delta),wins=sum(x>0 for x in delta),pairs=rounds))
            print('rope-timing',rank,[(r['variant'],r['new_us'],r['saving_us']) for r in m if r['gpu']==3+rank],flush=True)
            del graphs,table,outs,inputs
    for name,rows in [('summary',m),('timings',ts)]:
        with (D/('rope-'+name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    files=[D/n for n in ('rope12.py','rope12.cu','benchrope.py','librope12.so','buildrope.sh','rope-summary.csv','rope-timings.csv')]
    files.append(V/'model_executor/models/qwen3_dflash.py')
    (D/'rope-verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':run()
