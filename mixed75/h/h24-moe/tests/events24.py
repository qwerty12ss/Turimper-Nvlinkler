import os,sys,json,time,random,statistics as st,csv
from pathlib import Path
import torch as t
dev=int(sys.argv[1])
t.cuda.set_device(dev)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.utils.humming import humming_forward,LayerConfig,create_humming_locks
f=Path(os.environ['F']);cfg=json.loads((f/'tests/humming.json').read_text())
t.manual_seed(2200+dev); rand=random.Random(384+dev)
print(t.cuda.get_device_name(),dev)
sys.path.insert(0,str(f/'src'))
from plan24 import Plan
P=Plan(Path(os.environ['Y'])/'partition.so',t.device('cuda',dev))
def flat(al,m):
    r,e,n=al
    n=int(n.item())
    x=r[:n];y=e[:n//m].repeat_interleave(m)
    return (x+y*36864)[x<36864].sort().values
def bench(sub):
    a=cfg[sub]
    layer=LayerConfig(**json.loads(a['layer']))
    K,N=layer.shape_k,layer.shape_n
    n=4608
    topk=8 if sub=='w13' else 1
    x=t.randn((n*8//topk,K),dtype=t.float16,device='cuda')
    packed=t.randint(0,116,(256,K//16,N*4,4),dtype=t.uint8,device='cuda').view(t.int32).squeeze(-1)
    scale=t.rand(256,K//128,N,device='cuda',dtype=t.float16)*.002
    locks=create_humming_locks('cuda')
    y=t.empty(n*8,N,device='cuda',dtype=t.float16)
    m=t.arange(256,dtype=t.int32,device='cuda')
    m[176:]=-1
    for case in ('uniform','skew','realmix','one','empty'):
        ids=t.randint(0,256,(n,8),dtype=t.int32,device='cuda')
        if case=='skew':ids[::2,:4]%=24
        if case=='realmix':ids[:2700,:5]%=48
        if case=='one':ids.fill_(3)
        if case=='empty':ids.fill_(201)
        full=moe_align_block_size(ids,64,256,m,ignore_invalid_experts=True)
        P.run(*full)
        refidx=flat(full,64)
        assert t.equal(refidx,t.cat([flat(P.big,64),flat(P.small,32)]).sort().values)
        print(sub,case,'useful',refidx.numel(),'padded',full[2].item(),'new',P.big[2].item(),P.small[2].item())
        def make(al,M,B,U,C,raster=1):
            z=dict(a['tune'][-1][-1],raster_group_m=raster,block_shape=[M,B,32],warp_shape=[M,U,32],num_ctas_per_sm=C,use_stream_k=False,use_f16_accum=False)
            kw=dict(inputs=x,weight=packed,weight_scale=scale,outputs=y,top_k=topk,sorted_ids=al[0],expert_ids=al[1],num_tokens_padded=al[2],locks=locks,valid_shape_m=n*8,compute_config=json.dumps(a['compute']),tuning_config=json.dumps([[0,1073741824,z]]))
            return lambda:humming_forward(layer,**kw)
        big=make(P.big,64,256,64,2)
        def pair(fn,th=32):
            def run():
                P.run(*full,threshold=th)
                big()
                fn()
            return run
        tiny=make(P.small,32,128,32,3)
        main=t.cuda.current_stream()
        aux=t.cuda.Stream()
        ready=t.cuda.Event();done=t.cuda.Event()
        def dual(rev):
            def run():
                P.run(*full)
                ready.record(main);aux.wait_event(ready)
                if rev:
                    with t.cuda.stream(aux):tiny()
                    big()
                else:
                    big()
                    with t.cuda.stream(aux):tiny()
                done.record(aux);main.wait_event(done)
            return run
        jobs={'base':make(full,64,256,64,2),'n128':pair(tiny),'smallFirst':dual(True),'bigFirst':dual(False)}
        for name,job in jobs.items():
            y.fill_(-.0625);job()
            if name=='base':
                ref=y.clone()
                assert t.isfinite(ref).all()
            assert t.equal(y.view(t.int16),ref.view(t.int16)),(case,sub,name)
        if case in ('one','empty'):continue
        samples={name:[] for name in jobs}
        for rep in range(24):
            for name in rand.sample(list(jobs),len(jobs)):
                y.fill_(-.0625)
                aa=t.cuda.Event(enable_timing=True);bb=t.cuda.Event(enable_timing=True)
                aa.record()
                for _ in range(5):jobs[name]()
                bb.record();bb.synchronize()
                assert t.equal(y.view(t.int16),ref.view(t.int16))
                if rep>=4:
                    us=aa.elapsed_time(bb)*200
                    samples[name].append(us);out.writerow([sub,case,rep,name,us,0])
        print('medians us',sub,case,{k:round(st.median(v),2) for k,v in samples.items()})
with open(f/'data'/f'events24-{dev}.csv','w') as fo:
    out=csv.writer(fo,lineterminator='\n');out.writerow(['sub','case','rep','name','us','changed'])
    for sub in ('w13','w2'):bench(sub)
print('COMPLETE')
