import os,sys,ctypes as c,torch as t,json,csv,statistics as st,random
from pathlib import Path
d=int(sys.argv[1]);t.cuda.set_device(d);t.manual_seed(130+d);rng=random.Random(384)
from vllm import _custom_ops
from vllm.utils.humming import LayerConfig,may_process_input
from vllm.model_executor.layers.quantization.utils.humming.activation import get_humming_activation
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
f=Path(os.environ['F'])
cfg=LayerConfig(**json.loads(json.load((f/'tests/humming.json').open())['w2']['layer']))
kw=get_humming_activation(MoEActivation.SILU)
lib={}
for suf in ['zero']:
    fn=c.CDLL(os.environ['Y']+'/'+suf+'.so').run
    fn.argtypes=[c.c_void_p]*5+[c.c_int,c.c_int,c.c_void_p];lib[suf]=fn
s=t.cuda.current_stream().cuda_stream
n=36864
with (f/'data'/f'zero-{d}.csv').open('w') as stream:
    out=csv.writer(stream,lineterminator='\n');out.writerow(['kind','pattern','variant','wrong','median_us'])
    lut=t.empty((256,256),dtype=t.float16,device='cuda')
    val=t.arange(65536,dtype=t.int32,device='cuda').short().view(t.float16).reshape(256,256)
    t.ops._C.silu_and_mul(lut,t.cat([val,t.ones_like(val)],1))
    for test in (0,1,2,3):
        ids=t.randint(0,256,(n,),dtype=t.int32,device='cuda')
        sel=t.randperm(256,device='cuda')<(80 if test==0 else 128)
        x=t.randn((n,512),dtype=t.float16,device='cuda')*3
        allval=t.arange(65536,dtype=t.int32,device='cuda').short().view(t.float16)
        allval[~t.isfinite(allval)]=0
        x[:256,:256].copy_(allval.view(256,256));x[256:512,256:].copy_(allval.view(256,256))
        if test>=2:x[:,:256].copy_(allval.repeat(144).view(n,256))
        if test==3:x[:,256:]=-0.
        o=t.empty((n,256),dtype=t.float16,device='cuda')
        def mar():t.ops._C.silu_and_mul(o,x)
        def hum():may_process_input(cfg,inputs=x,outputs=o,token_scales=None,hadamard_block_size=None,layout='normal',expert_tokens=None,scatter_idx=None,num_valid_tokens=None,**kw)
        for k,base in [('h',hum),('m',mar)]:
            m=t.where(sel if k=='m' else ~sel,1,-1).int()
            if test>=2:m.fill_(1)
            active=m[ids.long()]>=0
            base();ref=o.clone();ref[~active]=0.
            p=[z.data_ptr() for z in [x,o,ids,m,lut]]
            stats={'ref':base}
            for name,fn in lib.items():
                for v in ([0,3] if k=='h' else [1,6,7]):
                    def run(fn=fn,v=v,pad=1):assert fn(*p,pad,v,s)==0
                    run();bad=int((ref.view(t.int16)!=o.view(t.int16)).sum())
                    if bad:
                        i,j=(ref.view(t.int16)!=o.view(t.int16)).nonzero()[0].tolist()
                        print('mismatch',k,v,bad,float(x[i,j]),float(x[i,j+256]),float(ref[i,j]),float(o[i,j]))
                        out.writerow([k,test,name+str(v),bad,''])
                    else:
                        stats[name+str(v)]=run
                        stats[name+str(v)+'s']=lambda f=run:f(pad=0)
            samples={v:[] for v in stats};events=[]
            for j in range(26):
                for v in rng.sample(list(stats),len(stats)):
                    a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                    a.record()
                    for i in range(8):stats[v]()
                    b.record();events.append((j,v,a,b))
            t.cuda.synchronize()
            for j,v,a,b in events:
                if j>=4:samples[v].append(125*a.elapsed_time(b))
            for v,vals in samples.items():out.writerow([k,test,v,0,st.median(vals)])
            print(k,test,{k:round(st.median(vals),2) for k,vals in samples.items()},flush=True)
