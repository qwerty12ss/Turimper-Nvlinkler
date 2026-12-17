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
def tune(sub):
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
    u=t.randperm(256,device='cuda').int()
    m=t.where(u<80,-1,t.arange(256,device='cuda',dtype=t.int32))
    ids=t.randint(0,256,(n,8),dtype=t.int32,device='cuda')
    if dev:ids[::2,:4]%=24
    ali={}
    for M in (64,32):
        ali[M]=moe_align_block_size(ids,M,256,m,ignore_invalid_experts=True)
        print(sub,M,'padded',ali[M][-1].item())
    def profile(M,W,B,U,C):
        return dict(a['tune'][-1][-1],block_shape=[M,B,32],warp_shape=[W,U,32],num_ctas_per_sm=C,use_stream_k=False,use_f16_accum=False)
    options={'base':profile(64,64,256,64,2),'n128':profile(64,64,128,64,3),'n128d':profile(64,64,128,32,3),'w32':profile(64,32,256,64,2),'m32':profile(32,32,256,64,2),'m32d':profile(32,32,128,32,3)}
    fs={}
    def setup(z):
        d=z['block_shape'][0]
        s,e,pad=ali[d]
        conf=json.dumps([[0,1073741824,z]])
        kw=dict(inputs=x,weight=packed,weight_scale=scale,outputs=y,top_k=topk,sorted_ids=s,expert_ids=e,num_tokens_padded=pad,locks=locks,valid_shape_m=n*8,compute_config=json.dumps(a['compute']),tuning_config=conf)
        return lambda:humming_forward(layer,**kw)
    for name,z in options.items():
        try:
            fun=setup(z);y.fill_(-.0625)
            print('try',sub,name,flush=True)
            fun();t.cuda.synchronize()
            if name=='base':
                ref=y.clone()
                assert t.isfinite(ref).all() and (ref!=-.0625).any()
            delta=int((y.view(t.int16)!=ref.view(t.int16)).sum())
            print('bits',name,delta,flush=True)
            if delta==0:fs[name]=fun
        except Exception as ex:
            if name=='base':raise
            print('failed',str(ex)[-320:])
    data=[]
    for j in range(25):
        for name in rand.sample(list(fs),len(fs)):
            s=t.cuda.Event(enable_timing=True);e=t.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(4):fs[name]()
            e.record()
            if j>=4:data.append((j,name,s,e))
    t.cuda.synchronize()
    stats={m:[] for m in fs}
    for j,name,s,e in data:
        val=s.elapsed_time(e)*250
        stats[name].append(val);out.writerow([sub,j,name,val])
    print(sub,'us',{k:round(st.median(v),2) for k,v in stats.items()})
with open(f/'data'/f'hum-{dev}.csv','w') as fo:
    out=csv.writer(fo,lineterminator='\n');out.writerow(['sub','i','method','us'])
    for sub in ('w2','w13'):tune(sub)
print('COMPLETE')
