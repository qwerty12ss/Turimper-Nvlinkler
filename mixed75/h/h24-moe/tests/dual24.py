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
import radix
a=cfg['w13']
layer=LayerConfig(**json.loads(a['layer']))
x=t.randn(4608,2048,dtype=t.float16,device='cuda')
packed=t.randint(0,116,(256,128,2048,4),dtype=t.uint8,device='cuda').view(t.int32).squeeze(-1)
scale=t.rand(256,16,512,device='cuda',dtype=t.float16)*.002
locks=create_humming_locks('cuda')
y=t.empty(36864,512,device='cuda',dtype=t.float16)
ids4=json.load(open('mix.json'))['ids'][1]
packs=Path.home()/'.local/share/ai-models/qwen4-sm75-w2d-packs'
assert (packs/'packs.json').read_bytes()==Path('packs.json').read_bytes()
meta=json.loads((packs/f'packed30-{dev}.json').read_text())['1']
data=t.from_file(str(packs/f'pack30-{dev}'),size=2717947712,dtype=t.uint8)
weights=tuple(data[a:a+b].view(getattr(t,dtype)).view(shape).cuda() for a,b,dtype,shape in meta)
emap=t.full((256,),-1,dtype=t.int32)
emap[ids4]=t.arange(len(ids4),dtype=t.int32)
emap=emap.cuda()
m=t.arange(256,dtype=t.int32,device='cuda').masked_fill_(emap>=0,-1)
p=t.rand((4608,8),device='cuda').softmax(1)
ids=t.randint(0,256,(4608,8),dtype=t.int32,device='cuda')
if dev:ids[::2,:4]%=24
s,e,n=moe_align_block_size(ids,64,256,m,ignore_invalid_experts=True)
z=dict(a['tune'][-1][-1],use_stream_k=False)
kw=dict(inputs=x,weight=packed,weight_scale=scale,outputs=y,top_k=8,sorted_ids=s,expert_ids=e,num_tokens_padded=n,locks=locks,valid_shape_m=36864,compute_config=json.dumps(cfg['compute']),tuning_config=json.dumps([[0,1073741824,z]]))
scratch=t.empty(36864*2048,device='cuda',dtype=t.float16)
scratch2=t.empty(36864,256,device='cuda',dtype=t.float16)
out=t.empty_like(x)
copy=t.empty_like(x)
def mar(inp):
    return radix.invoke(weights,inp,ids,p,emap,stable_rows=True,moe_sum=lambda h,*args:h,intermediate_cache13=scratch,intermediate_cache2=scratch2,output=out)
main=t.cuda.current_stream()
aux=t.cuda.Stream()
def run(mode):
    if mode=='serial':r=mar(x)
    else:
        if mode=='copy':copy.copy_(x)
        aux.wait_stream(main)
        with t.cuda.stream(aux):r=mar(copy if mode=='copy' else x)
    humming_forward(layer,**kw)
    if mode!='serial':main.wait_stream(aux)
    return r
y.fill_(0);scratch.zero_();valid=emap[ids]>=0
r0=run('serial')[valid].clone()
y0=y.clone()
assert t.isfinite(r0).all() and t.isfinite(y0).all()
def eq(a,b):return t.equal(a.view(t.int16),b.view(t.int16))
stats={k:[] for k in ['serial','parallel','copy']}
with open(f/'data'/f'dual24-{dev}.csv','w') as fo:
    writer=csv.writer(fo,lineterminator='\n');writer.writerow(['rep','mode','us'])
    for rep in range(32):
        for mode in rand.sample(list(stats),3):
            y.zero_();scratch.zero_()
            aa=t.cuda.Event(enable_timing=True);bb=t.cuda.Event(enable_timing=True)
            aa.record()
            for _ in range(4):r=run(mode)
            bb.record();bb.synchronize()
            assert eq(r[valid],r0) and eq(y,y0)
            if rep>=6:
                us=aa.elapsed_time(bb)*250
                stats[mode].append(us);writer.writerow([rep,mode,us])
print('all live words exact',len(r0),{k:st.median(v) for k,v in stats.items()})
