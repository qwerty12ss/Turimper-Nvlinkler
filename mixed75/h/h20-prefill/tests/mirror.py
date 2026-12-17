import os,torch as t,sys,statistics as st,csv,random,ctypes as c
d=int(sys.argv[1]);t.cuda.set_device(d);t.manual_seed(439+d);rng=random.Random(23)
fn=c.CDLL(os.environ['Y']+'/mirror.so').sendadd
fn.argtypes=[c.c_void_p]*4+[c.c_int,c.c_void_p]
with open(os.environ['F']+f'/data/mirror-{d}.csv','w') as f:
 out=csv.writer(f,lineterminator='\n');out.writerow(['pattern','rep','method','us','changed'])
 for test in range(4):
    a,b=t.randn((2,4608,2048),dtype=t.float16,device='cuda')
    if test==1:a[::2,:]=-0.;b[::2,:]=-0.
    if test==2:a*=.000001;b*=.0000001
    if test==3:a*=65504;b*=3
    r=a+b;z=t.empty_like(r);p=t.empty_like(z[:2304])
    def base():
        t.add(a,b,out=z)
        p.copy_(z.view(2,2304,2048)[d])
    def fused():
        rc=fn(a.data_ptr(),b.data_ptr(),z.data_ptr(),p.data_ptr(),d,t.cuda.current_stream().cuda_stream)
        assert not rc
    ops=dict(ref=base,j=fused)
    stats={k:[] for k in ops}
    for j in range(43):
        for k in rng.sample(list(ops),2):
            start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            start.record()
            for rep in range(5):ops[k]()
            end.record();end.synchronize()
            if j>=4:
                val=start.elapsed_time(end)*200;stats[k].append(val);out.writerow([test,j-4,k,val,0])
            assert t.equal(z.view(t.int16),r.view(t.int16)) and t.equal(p.view(t.int16),r.view(2,2304,2048)[d].view(t.int16))
    print(test,'exact',{k:round(st.median(v),1) for k,v in stats.items()})
