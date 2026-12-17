"""CMP replay with actual H17 routing code, packed Triton producer and a local shard."""
from final_test import *
import ast,types,textwrap,json
assert __debug__
os.environ['TRITON_CACHE_DIR']=str(B/'triton')
os.environ['HYBRID_FUSED']='1'
os.environ.pop('HYBRID_SORT',None)
sys.path.append(str(X/'.build/site'))
import gdn14prep,h11qsa,qsa10,prefill75,audit14
cfg=json.loads((B/'candidate/mode13').read_text())
assert cfg['prefill17']==0 and cfg['variant17']==3
pp17.begin(cfg)
assert pp17._mode==0
cfg['name']='local'
audit14.begin(cfg,0)
qsa10._h11_width=49152
qsa10._live_calls=0
prefill75.order=2
# Only substitute the request-active flag. All ops here run locally.
box=types.SimpleNamespace
sys.modules['k7_routes']=box(tag='local',pool=box(hot=box(live=True)))
src=(B/'candidate/.build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py').read_text()
body=src[src.index('    for query_start in range(shard_start, shard_end, rows_per_chunk):'):]
body=body[:body.index('        if os.getenv("HYBRID_SORT")=="canonical"')]
exec('def local_index(q,k_cache,page_table,visible_blocks,logits_workspace,topk_workspace,block_indices,logits_width,shard_end):\n'
     '    rows=4608;shard_start=0;rows_per_chunk=logits_workspace.numel()//logits_width//16*16\n'
     '    fused75=True;token_topk=2048;compress_ratio=4\n'+body)
gd=ast.parse((B/'candidate/gdn14.py').read_text())
gd.body=[f for f in gd.body if isinstance(f,ast.FunctionDef) and f.name in ('prep','forward')]
ctx=dict(pipeline14=pipeline14,gdn14prep=gdn14prep,torch=t,pair=None,mode='packed',calls=0,produced=0,consumed=0)
exec(compile(gd,'gdn14.py','exec'),ctx)
t.manual_seed(1244)
def rand(*a):return t.randn(*a,device='cuda')
post=dict(conv_output=rand(4608,4096).half(),a=rand(4608,16).half(),b=rand(4608,16).half(),
          A_log=rand(16),dt_bias=rand(16),num_k_heads=8,head_k_dim=128,head_v_dim=128,apply_l2norm=True)
q=rand(4608,4,128).half()
kv=k.unsqueeze(2)
ids=t.empty((4608,512),device='cuda',dtype=t.int32)
init=rand(3,1,16,128,128)*.2
states=init.clone()
def one():
    ans=[]
    for i in range(3):
        packed=ctx['prep'](**post)
        a=tuple(z.unsqueeze(0) for z in packed)+(states[i],128**-.5)
        ans.append(ctx['forward'](pipeline14.gdn_forward,a,{})[0])
    local_index(q,kv,table.view(1,-1),vis,buf,m,ids,width,2368)
    return ans
def check(mode):
    pp17.begin(dict(cfg,prefill17=mode))
    tracker=[]
    previous=pp17._launch
    def track(f,*a):
        tracker.append(f.__name__)
        return previous(f,*a)
    pp17._launch=track
    states.copy_(init);ids.fill_(-9)
    try:out=one()
    finally:pp17._launch=previous
    batch=buf.numel()//width//16*16
    assert tracker==['run']*(3 if mode&1 else 0)+['compact' if width>=49152 else 'dense']*(math.ceil(2368/batch) if mode&2 else 0),tracker
    return [*out,states.clone(),ids[:2368].clone()]
with open('combined.csv','w') as f:
    w=csv.writer(f);w.writerow(['step','pair','mode','ms'])
    for step in (28,56,113):
        width=1152*step
        vis=(t.arange(1,4609,device='cuda',dtype=t.int32)//4)+width-1152
        golden=check(0)
        for mode in [1,2,3,3,2,1,0]:
            alt=check(mode)
            assert all(t.equal(x.view(t.uint8),y.view(t.uint8)) for x,y in zip(golden,alt))
        times=[[] for _ in range(4)]
        for p in range(20):
            for mode in rng.sample(list(range(4)),4):
                pp17.begin(dict(cfg,prefill17=mode));states.copy_(init)
                a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                a.record();res=one();b.record();b.synchronize()
                if p>=3:
                    times[mode].append(a.elapsed_time(b))
                    w.writerow([step,p-3,mode,times[mode][-1]])
        print(step,'exact modes 0 1 2 3 x2. median ms',[round(st.median(x),5) for x in times],flush=True)
        f.flush()
pp17.finish()
assert ctx['produced']==ctx['consumed']==ctx['calls']
assert pp17._mode==0
print('PASS',ctx['consumed'],'GDN calls')
