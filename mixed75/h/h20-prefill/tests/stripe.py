import os,torch as t,sys,statistics as st,csv,random
d=int(sys.argv[1]);t.cuda.set_device(d);t.manual_seed(760+d);rng=random.Random(23)
with open(os.environ['F']+f'/data/stripe-{d}.csv','w') as f:
 out=csv.writer(f,lineterminator='\n');out.writerow(['pattern','rep','method','us','changed'])
 for test in range(4):
    x=t.randn((4608,2048),dtype=t.float16,device='cuda')
    w=t.randn((2048,2048),dtype=t.float16,device='cuda')*.015625
    if test==1:x*=.0001
    if test==2:w=t.sign(w)*.0625
    if test==3:x[0::2]=0.;w[:,::3]=-0.
    ref=t.nn.functional.linear(x,w)
    z=t.empty_like(ref)
    def base():return t.nn.functional.linear(x,w)
    def split():
        for start in [2304*d,2304*(d^1)]:t.mm(x[start:start+2304],w.T,out=z[start:start+2304])
        return z
    def sliced():
        for a,b in [(0,2048),(2048,4608)]:t.mm(x[a:b],w.T,out=z[a:b])
        return z
    opt=dict(base=base,split=split,sliced=sliced)
    stats={k:[] for k in opt};bad={k:int((v().view(t.int16)!=ref.view(t.int16)).sum()) for k,v in opt.items()}
    for j in range(43):
        for k in rng.sample(list(opt),len(opt)):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record()
            for rep in range(5):opt[k]()
            b.record();b.synchronize()
            if j>=4:
                val=a.elapsed_time(b)*200;stats[k].append(val);out.writerow([test,j-4,k,val,bad[k]])
    print(test,bad,{k:round(st.median(v),1) for k,v in stats.items()})
