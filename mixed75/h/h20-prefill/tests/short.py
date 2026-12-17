from pathlib import Path
import torch as t,os,sys,ctypes as ct,math,random,csv,statistics as st
d=int(sys.argv[1]);t.cuda.set_device(d);t.set_grad_enabled(False)
os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='4'
import pipeline12b as ref
P=ct.c_void_p
f=Path(os.environ['F'])
rand=random.Random(741+d)
def probe(n,seed):
    t.manual_seed(seed)
    lib=ct.CDLL(str(Path(os.environ['Y'])/f'short{n}.so'))
    fn=lib.run;fn.argtypes=[P]*7+[ct.c_float,P]
    normal=lambda *shape:t.randn(*shape,device='cuda')
    q,k=[t.nn.functional.normalize(normal(1,n,8,128),dim=-1).half() for i in [0,1]]
    v=normal(1,n,16,128).half();g=-t.rand(1,n,16,device='cuda')*.08;b=t.sigmoid(normal(*g.shape))
    init=normal(1,16,128,128)
    if seed%2:init.zero_()
    sc=float(128**-.5)
    def base(x):
        return ref.gdn_forward(q,k,v,g,b,x,sc)
    def pack(a):return a.unflatten(-1,(8,16)).transpose(-2,-1).contiguous().view_as(a)
    def fast(x):
        y=t.empty_like(v)
        parts=(pack(q),pack(k),v,g,b,x,y)
        assert not fn(*(o.data_ptr() for o in parts),sc,t.cuda.current_stream().cuda_stream)
        return y,x
    times=[[],[]]
    for i in range(24):
        seq=[0,1];rand.shuffle(seq)
        vals={}
        for j in seq:
            work=init.clone()
            start=t.cuda.Event(enable_timing=True);stop=t.cuda.Event(enable_timing=True)
            start.record()
            vals[j]=[base,fast][j](work)
            stop.record();stop.synchronize()
            val=start.elapsed_time(stop)*1000
            if i>=4:times[j].append(val)
        diff=[int((a.view(t.uint8)!=b.view(t.uint8)).sum()) for a,b in zip(vals[0],vals[1],strict=True)]
        if i>=4:out.writerow([n,seed,i,times[0][-1],times[1][-1],*diff])
        if any(diff):raise ValueError((n,seed,i,diff))
    a,b=map(st.median,times)
    print(n,seed,round(a,2),round(b,2),round(30*(a-b)/1000,3),'ms per 30 layers saved',flush=True)
with (f/'data'/f'short-{d}.csv').open('w') as dest:
    out=csv.writer(dest,lineterminator='\n');out.writerow(['n','seed','rep','base_us','fast_us','changed_output','changed_state'])
    for n in [1280,1792,2048]:
        for seed in range(400+2*d,402+2*d):probe(n,seed)
