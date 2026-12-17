import os,torch as t,ctypes as ct,random,csv,statistics as st,sys
from pathlib import Path
dev=int(sys.argv[1]);t.cuda.set_device(dev);assert t.cuda.get_device_capability()==(7,5)
t.manual_seed(7337+dev);rng=random.Random(974);B=Path(os.environ['Y'])
def load(name):
    f=ct.CDLL(str(B/(name+'.so'))).run
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*11+[ct.c_int,ct.c_void_p];f.restype=ct.c_int
    return f
lib={n:load(n) for n in ["d0","d3","h0","h1","h2","h3","h4","h5"]}
def one(N,R,T,ps,mode,out):
    def ri(hi,*shape):return t.randint(0,hi,shape,device='cuda',dtype=t.int32)
    pages=(N+ps-1)//ps
    kv=ri(126,pages,ps,512).byte();k,v=kv.split(256,dim=-1)
    q,g=[t.randn((R,2048),device='cuda',dtype=t.float16) for _ in range(2)]
    req=t.zeros(R,dtype=t.int32,device='cuda')
    table=t.randperm(pages,dtype=t.int32,device='cuda')
    groups=ri(N//4,R,(T+3)//4)*4
    if mode=='reuse':
        groups[:,0:384]=groups[::128,0:384].repeat_interleave(128,0)[:R]
    ids=(groups[:,:,None]+t.arange(4,dtype=t.int32,device='cuda')).flatten(1)[:,:T]
    ids=t.cat([ids,t.full((R,1),T,device='cuda',dtype=t.int32)],1)
    if mode=='edge':
        ids[::2,-1]=T//2;ids[::5,-1]=0;ids[:,1:-1:7]=-1;ids[:,4:-1:9]=N+ps
        ids[3,-1]=T+7;table[0]=-1;table[1]=len(table);req[0]=-1;req[1]=2
    y={n:t.empty_like(q) for n in lib}
    args={n:[R,pages,ps,T,*[x.data_ptr() for x in (q,k,v,ids,table,req,y[n],g)],None,None,None,1,t.cuda.current_stream().cuda_stream] for n in lib}
    for n in lib:
        assert not lib[n](*args[n]);assert t.equal(y[n].view(t.int16),y['d0'].view(t.int16)),n
    if mode=='edge':print(N,T,'edge exact',flush=True);return
    stats={n:[] for n in lib}
    for j in range(16):
        for n in rng.sample(list(lib),len(lib)):
            x,z=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            x.record();assert not lib[n](*args[n]);z.record();z.synchronize()
            ms=x.elapsed_time(z)
            if j>=3:stats[n].append(ms);out.writerow([N,mode,j-3,n,ms])
    for n,vals in stats.items():
        assert t.equal(y[n].view(t.int16),y['d0'].view(t.int16))
        print(N,mode,n,round(st.median(vals),4),'ms',round(100*(1-st.median(x/y for x,y in zip(vals,stats['d0']))),2),'% saved',flush=True)
with open(Path(os.environ['F'])/'data'/f'triple-{dev}.csv','w') as f:
    out=csv.writer(f,lineterminator='\n');out.writerow(['tokens','mode','pair','method','ms'])
    for n in [35,2051]:one(8192,127,n,64,'edge',out)
    for n in [131072,262144,524288]:
        for m in ['uniform','reuse']:one(n,4608,2051,2304,m,out)
