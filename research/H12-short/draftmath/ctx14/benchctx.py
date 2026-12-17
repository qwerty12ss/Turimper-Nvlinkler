"""Short local DFlash2 context benchmark against the exact JIT and vLLM operators."""
import os,subprocess,csv,json,random,statistics as S,hashlib,time,tempfile,sys
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent
sys.path.append(str(D.parent))
import bench
V=bench.LAB/'.build/site/vllm'
RESHAPE=V/'v1/attention/ops/triton_reshape_and_cache_flash.py'
def source():
    s=RESHAPE.read_text()
    return ('import triton\nfrom triton import language as tl\n'
            'FP8_MAX: tl.constexpr = 448.0\nFP8_MIN: tl.constexpr = -448.0\n'
            +s[s.index('@triton.jit'):s.index('@triton.jit',s.index('@triton.jit')+1)])
def run(ref):
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,ctx14
    torch.ops.load_library(str(V/'_C_stable_libtorch.abi3.so'))
    ops=torch.ops._C
    assert torch.cuda.device_count()==2
    stats=[];times=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(3661+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            # Ten layers fit into a single page allocation with the exact production pitch.
            cache=torch.empty_strided((10,284,1,2304,256),(589824,6635520,256,256,1),
                                      dtype=torch.float16,device='cuda')
            cache.fill_(37.)
            caches=list(cache.unbind(0))
            x0=vals(8,5,2,1,128);w=vals(5,128);table=vals(524400,128).clamp_(-1.,1.)
            context=vals(8,2048)
            position=torch.arange(131072,131080,device='cuda',dtype=torch.int64)
            scales=torch.ones((1,),device='cuda',dtype=torch.float32)
            model=SimpleNamespace(
                _num_attn_layers=5,_num_kv_heads=1,_head_dim=128,_rope_head_size=128,
                _rope_is_neox=True,_rms_norm_eps=1.e-6,_k_norm_weights=w,_rope_cos_sin_cache=table,
                layers=[SimpleNamespace(self_attn=SimpleNamespace(v_scale=None),use_sm75_transport=True) for _ in range(5)],
                _attn_layers=[SimpleNamespace(kv_cache=k) for k in caches[5:]],
                _project_context_kv_token_major=lambda c,n,*args:x0[:n])
            def baseline(n,mapping):
                x=x0[:n].permute(2,1,0,3,4).contiguous()
                k=x[0];v=x[1];y=torch.empty_like(k)
                ops.rms_norm(y,k,w,1.e-6)
                ops.rotary_embedding(position[:n].repeat(5),y.view(5*n,128),None,128,table,True)
                for i,buf in enumerate(caches[:5]):
                    slot=mapping[i] if isinstance(mapping,list) else mapping
                    if slot is None:continue
                    kc,vc=buf.transpose(1,2).split(128,dim=-1)
                    ref.reshape_and_cache_kernel_flash[(n,1)](y[i],v[i],kc,vc,slot,scales,scales,
                        y[i].stride(0),v[i].stride(0),kc.stride(0),kc.stride(2),0,0,kc.stride(1),
                        1,128,2304,1,False,0,False,128,num_warps=16,num_stages=10)
            def candidate(j,n,mapping):
                ctx14.variant=j
                assert ctx14.apply(model,context[:n],position[:n],mapping)
            def call(j,n,mapping):
                if j<0:baseline(n,mapping)
                else:candidate(j,n,mapping)
            errors=torch.zeros((6,2),dtype=torch.int64,device='cuda')
            count=0;cases=0
            for n in (1,3,7,8):
                for kind in (torch.int32,torch.int64):
                    for mode in (0,1):
                        matrix=torch.full((5,n),-1,device='cuda',dtype=kind)
                        mapping=matrix[0] if not mode else [matrix[i] if i!=2 else None for i in range(5)]
                        graphs={}
                        for j in range(-1,6):
                            call(j,n,mapping)
                            g=torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g,stream=stream):call(j,n,mapping)
                            graphs[j]=g
                        samples=72 if n==8 else 17
                        for it in range(samples):
                            x0.normal_().mul_(2**((it%20)-12))
                            if it%17==0:x0.zero_()
                            if it%17==13:x0.fill_(1.)
                            if it%7==0:w.normal_()
                            offset=[0,2040,2300,131071,262134,524284][it%6]
                            position.copy_(torch.arange(8,device='cuda',dtype=torch.int64)+offset)
                            block=torch.randint(0,283,(5,1),device='cuda',dtype=kind)
                            if it%5==1:block.fill_(282)
                            if it%5==0:block.zero_()
                            # Force a physical page jump and use interleaved padding.
                            base=block*2304+(2300 if it%2 else 0)
                            raw=base+torch.arange(n,dtype=kind,device='cuda')
                            mask=torch.rand((5,n),device='cuda')<0.24
                            if it%7==0:mask.fill_(True)
                            if it%7==1:mask.fill_(False)
                            matrix.copy_(torch.where(mask,-1,raw))
                            probe=raw.long().flatten()
                            probe=torch.cat((probe,probe-1,probe+1)).clamp_(0,284*2304-1)
                            p=probe//2304;u=probe%2304
                            cache[:,p,0,u,:]=37.
                            graphs[-1].replay()
                            a=cache[:5,p,0,u,:].view(torch.int16)
                            for j in range(6):
                                cache[5:,p,0,u,:]=37.
                                graphs[j].replay()
                                b=cache[5:,p,0,u,:].view(torch.int16)
                                errors[j,0].add_((a[...,:128]!=b[...,:128]).sum())
                                errors[j,1].add_((a[...,128:]!=b[...,128:]).sum())
                            count+=a.numel();cases+=1
                        del graphs
            stream.synchronize()
            # Catch any unintended writes outside the probed pages.
            complete=torch.equal(cache[:5].view(torch.int16),cache[5:].view(torch.int16))
            print('context14-bitdiff',rank,count,cases,errors.cpu().tolist(),'full cache',complete,flush=True)
            assert complete
            errors=errors.sum(dim=1).cpu().tolist()
            mapping=[torch.arange(131070+i,131078+i,device='cuda',dtype=torch.int64) for i in range(5)]
            graph={}
            for j in range(-1,6):
                call(j,8,mapping)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    for _ in range(8):call(j,8,mapping)
                graph[j]=g
            for _ in range(8):
                for g in graph.values():g.replay()
            rounds=17;iters=24;events=[]
            rng=random.Random(921+rank)
            for pair in range(rounds):
                order=list(range(6));rng.shuffle(order)
                for j in order:
                    for current in ([-1,j] if rng.choice([False,True]) else [j,-1]):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graph[current];g.replay();a.record()
                        for _ in range(iters):g.replay()
                        b.record();events.append((pair,j,current,a,b))
            stream.synchronize()
            data={}
            for pair,j,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters/8
                times.append(dict(gpu=3+rank,pair=pair,variant=j,arm=current,us=us))
                data[pair,j,current]=us
            for j in range(6):
                before=[data[it,j,-1] for it in range(rounds)]
                after=[data[it,j,j] for it in range(rounds)]
                delta=[a-b for a,b in zip(before,after)]
                stats.append(dict(gpu=3+rank,variant=j,cases=cases,compared=count,bitdiff=errors[j],v6_us=S.median(before),
                              new_us=S.median(after),saving_us=S.median(delta),wins=sum(x>0 for x in delta),pairs=rounds))
            print('context14-timing',rank,[(r['variant'],round(r['saving_us'],2),r['wins']) for r in stats if r['gpu']==3+rank],flush=True)
            del graph,cache,caches,model,table
            bench.csvsave(D/'summary.csv',stats);bench.csvsave(D/'timings.csv',times)
    files=[D/n for n in ('ctx14.py','ctx14.cu','benchctx.py','libctx14.so','build.sh','summary.csv','timings.csv')]
    files.extend([D.parent/'bench.py',RESHAPE,V/'model_executor/models/qwen3_dflash.py'])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        run(bench.module(Path(tmp),source()))
