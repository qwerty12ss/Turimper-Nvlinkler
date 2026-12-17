import os,sys,ctypes as ct,random,csv,statistics as st,math
from pathlib import Path
import torch as t
os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='8'
sys.path.insert(0,os.environ['X'])
import pipeline14 as ref
B=Path(os.environ['B'])
assert t.cuda.device_count()==1 and 'CMP 50HX' in t.cuda.get_device_name()
t.set_grad_enabled(False)
P=ct.c_void_p
def load(name):
    f=ct.CDLL(str(B/(name+'.so'))).run
    f.argtypes=[P]*(7 if name in ('fast','b6','b6t','b7','b8') else 9)+[ct.c_float,P,ct.c_int]; f.restype=ct.c_int
    return f
def test(seed,mode,methods,rounds,out):
    t.manual_seed(seed)
    rand=lambda *s:t.randn(*s,device='cuda')
    q,k=[t.nn.functional.normalize(rand(1,4608,8,128),dim=-1).half() for _ in range(2)]
    v=rand(1,4608,16,128).half()
    g=-t.rand(1,4608,16,device='cuda')*.08
    b=t.sigmoid(rand(*g.shape))
    init=rand(1,16,128,128)*.05
    sc=1/math.sqrt(128)
    if mode=='zero':init.zero_(); b[:,::3].zero_(); g[:,::7].zero_()
    if mode=='slow':g.fill_(-.0001); b.fill_(.98)
    if mode=='sparse':k[:,::2].zero_();v[:,::2].zero_();g[:,::7]=-100
    a=[q,k,v,g,b]
    seq=t.tensor([0,4608],device='cuda',dtype=t.int32)
    starts=t.tensor([1,3],device='cuda',dtype=t.int64)
    stream=t.cuda.current_stream().cuda_stream
    states={n:init.clone() for n in methods}
    cp={n:t.full((4,16,128,128),9.25,device='cuda') for n in methods}
    buf={n:t.empty_like(v) for n in methods}
    def baseline():
        buf['ref'],_=ref.gdn_forward(*a,states['ref'],sc)
    funcs={'ref':baseline}
    for n in methods[1:]:
        src,m=n.split('-');f=load(src)
        args=[x.data_ptr() if x is not None else None for x in a+[states[n],buf[n]]+([] if src in ('fast','b6','b6t','b7','b8') else [None,None])]+[sc,stream,int(m)]
        def do(f=f,args=args):
            r=f(*args)
            if r: raise RuntimeError(r)
        funcs[n]=do
    for repeat in range(2):
        for n in methods:
            states[n].copy_(init)
            funcs[n]()
            values=[buf[n],states[n],cp[n]]
            if n=='ref' and repeat==0:
                golden=[x.clone() for x in values]
                assert all(t.isfinite(x).all() for x in golden)
            diff=[int((x.view(t.uint8)!=y.view(t.uint8)).sum()) for x,y in zip(values,golden)]
            if any(diff):raise ValueError((n,seed,mode,repeat,diff))
    print(seed,mode,'exact x2',flush=True)
    if not rounds:return
    stats={n:[] for n in methods}
    rng=random.Random(seed)
    for j in range(rounds+4):
        for n in rng.sample(methods,len(methods)):
            states[n].copy_(init)
            x,y=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            x.record()
            for i in range(5):funcs[n]()
            y.record(); y.synchronize()
            ms=x.elapsed_time(y)/5
            if j>=4:stats[n].append(ms);out.writerow([seed,mode,j-4,n,ms])
    for n,z in stats.items():
        print(n,round(st.median(z),5),'ms',round(100*(1-st.median(x/y for x,y in zip(z,stats['ref']))),2),'% saved',flush=True)
if __name__=='__main__':
    methods=['ref']+sys.argv[2:]
    with open(sys.argv[1]+'.csv','w') as f:
        out=csv.writer(f);out.writerow(['seed','mode','pair','method','ms'])
        for j,mode in enumerate(('normal','zero','sparse','slow')):
            test(int(os.getenv('SEED',19122026))+j,mode,methods,int(os.getenv('ROUNDS',15)) if j==0 else 0,out)
