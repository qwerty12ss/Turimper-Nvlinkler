import os,sys,ctypes as c,torch as t,statistics as st,csv,random
d=int(sys.argv[1]);t.cuda.set_device(d);t.manual_seed(20777+d);rng=random.Random(23)
lib=c.CDLL(os.environ['Y']+'/lt20.so')
p=c.c_void_p
lib.prepare.argtypes=[c.c_int]*3+[c.c_size_t];lib.gemm20.argtypes=[c.c_int]+[p]*4+[c.c_size_t,p]
tmp=t.empty(16*1024**2,dtype=t.uint8,device='cuda')
with open(os.environ['F']+f'/data/hotlt-{d}.csv','w') as f:
 out=csv.writer(f,lineterminator='\n');out.writerow(['m','n','k','index','id','tile','splitK','reduction','stages','changed','us','speed_pct'])
 for m,n,k in [(2304,6144,2048),(2304,8192,256),(2304,272,8192),(4608,512,2048),(4608,2048,256)]:
    x=t.randn((m,k),dtype=t.float16,device='cuda')
    w=t.randn((n,k),dtype=t.float16,device='cuda')*.015625
    z=t.empty((m,n),device='cuda',dtype=t.float16)
    args=(x.data_ptr(),w.data_ptr(),z.data_ptr(),tmp.data_ptr(),tmp.numel(),t.cuda.current_stream().cuda_stream)
    count=lib.prepare(m,n,k,tmp.numel())
    assert count>0,count
    def run(i):
        if i==-1:t.mm(x,w.T,out=z)
        else:assert lib.gemm20(i,*args)==0
    run(-1)
    ref=z.clone();stats={};bits={};algo={}
    for i in range(-1,count):
        info=(c.c_int*5)()
        if i>=0:
            assert lib.desc20(i,info)==0
            if lib.gemm20(i,*args):continue
        algo[i]=list(info);run(i)
        bits[i]=int((z.view(t.int16)!=ref.view(t.int16)).sum())
        if not bits[i]:stats[i]=[]
    for step in range(128):run(-1)
    events=[]
    for j in range(25):
        for i in rng.sample(list(stats),len(stats)):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record()
            for step in range(8):run(i)
            b.record();events.append((j,i,a,b))
    t.cuda.synchronize()
    for j,i,a,b in events:
        if j>=2:stats[i].append(a.elapsed_time(b)*125)
    base=st.median(stats[-1]);best=min(stats,key=lambda k:st.median(stats[k]))
    for i in bits:
        us=st.median(stats[i]) if i in stats else None
        out.writerow([m,n,k,i,*algo[i],bits[i],us,100*(base/us-1) if us else ''])
    print((m,n,k),len(stats)-1,'of',count,'exact',round(base,2),'best',best,round(st.median(stats[best]),2),round(100*(base/st.median(stats[best])-1),2),algo[best],flush=True)
