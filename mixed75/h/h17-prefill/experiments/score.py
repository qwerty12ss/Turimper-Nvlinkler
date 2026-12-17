from pathlib import Path
import os,sys,ctypes as ct,random,csv,statistics as st
import torch as t
X=Path(os.environ['X']);B=Path(os.environ['B'])
assert t.cuda.device_count()==1 and 'CMP 50HX' in t.cuda.get_device_name()
P=ct.c_void_p
def load(path,name,np,ni):
    f=getattr(ct.CDLL(str(path)),name)
    f.argtypes=[P]*np+[ct.c_int]*ni+[P];f.restype=ct.c_int
    return f
base=load(X/'qsa14_01.so','pre11',7,5)
alt=load(B/'pilot.so','run',8,5)
stream=t.cuda.current_stream().cuda_stream
def call(f,*args):
    rc=f(*(x.data_ptr() if t.is_tensor(x) else x for x in args),stream)
    if rc:raise RuntimeError(rc)
t.manual_seed(1645)
rng=random.Random(222)
def job(width,rows,kind,rounds,out):
    page=576; kb=6635520
    pages=(width+page-1)//page
    table=t.randperm(pages,dtype=t.int32,device='cuda')
    k=t.empty_strided((pages,page,128),(kb,128,1),device='cuda',dtype=t.float16)
    k.normal_()
    q=t.randn((rows,4,128),device='cuda',dtype=t.float16)
    vis=width-(t.arange(rows,0,-1,device='cuda',dtype=t.int32)//4)
    if kind=='ties':k.fill_(.25)
    if kind=='zeros':q.zero_()
    if kind=='tail':vis[0:16]=4095;vis[16:32]=4096
    z=t.empty(rows,width,device='cuda')
    m=t.empty(rows*1044,device='cuda',dtype=t.uint8)
    ids=t.empty(rows,512,device='cuda',dtype=t.int32)
    methods=[-1,0,1]+([2,3] if rows%32==0 else [])
    audit=t.zeros_like(z)
    def run(method,inspect=False):
        if method==-1:call(base,q,k,table,vis,z,ids,m,rows,width,kb,page,3 if inspect else 2)
        else:call(alt,q,k,table,vis,z,ids,m,audit if inspect else None,rows,width,kb,page,method)
    z.zero_();run(-1,True);gold=z.clone()
    run(-1);ref=ids.clone();meta=m[:16*rows].clone()
    for i in methods[1:]:
        audit.fill_(0);run(i,True)
        diff=(audit.view(t.int32)!=gold.view(t.int32)).sum().item()
        assert diff==0,(i,width,rows,diff,gold[0,:4],audit[0,:4])
        for repeat in range(2):
            ids.fill_(-9); run(i)
            assert t.equal(ids,ref),(i,width,kind,'top')
            assert t.equal(meta,m[:16*rows]),(i,width,kind,'metadata')
    print(width,rows,kind,'exact',int(meta.view(t.int32)[3]),'retry',flush=True)
    stats={i:[] for i in methods}
    if not rounds:return
    for j in range(rounds+5):
        for i in rng.sample(methods,len(methods)):
            start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):run(i)
            end.record();end.synchronize()
            ms=start.elapsed_time(end)/5
            if j>=5:stats[i].append(ms);out.writerow([width,rows,j-5,i,ms])
    for n,z in stats.items():
        print(n,round(st.median(z),5),'ms',round(100*(1-st.median(x/y for x,y in zip(z,stats[-1]))),2),'% saved',flush=True)
with open('score.csv','w') as f:
    out=csv.writer(f);out.writerow(['width','rows','pair','method','ms'])
    for w,r,kind in [(4608,48,'tail'),(32768,512,'normal'),(49152,336,'normal'),(65536,256,'normal'),(98304,160,'normal'),(131072,128,'normal'),(65536,64,'zeros'),(131072,64,'ties')]:
        job(w,r,kind,17 if kind=='normal' else 0,out)
