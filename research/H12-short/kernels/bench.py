"""MoE short graph replay on fixed TP2 captures. Never send prompts. Run using run.py under GPU gate."""
from pathlib import Path
import os,json,csv,hashlib,random,time,ctypes as ct,statistics as st
from dataclasses import dataclass
import torch,numpy as np
BASE=Path(__file__).parent.resolve()
ROOT=BASE.parents[2]
PERF=ROOT/'reports/qwen4-35b-sm75-tp2-20261204/performance'
REF=PERF/'tp2-H11-H11K-engine-1216'
SAMPLES=PERF/'tp2-ncu-5-1214/control'
P=ct.c_void_p;I=ct.c_int
ORDER=['128-jsonedit','256-diffedit','512-last']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def op(lib,name,args):
    v=getattr(lib,name);v.argtypes=args;v.restype=I;return v
def check(rc):
    if rc!=0:raise RuntimeError(('CUDA',rc))
def csvfile(p,r):
    assert r
    with p.with_suffix('.tmp').open('w',newline='') as f:
        d=csv.DictWriter(f,fieldnames=r[0]);d.writeheader();d.writerows(r)
    p.with_suffix('.tmp').replace(p)
def new_raw(n):return torch.zeros(n,device='cuda',dtype=torch.int32)
def f16(n):return torch.full(n,float('nan'),device='cuda',dtype=torch.float16)
def init(which):
    global route,maskroute,w13,w2,sum8,sum12,m13,m2
    assert __debug__ and torch.cuda.device_count()==2
    streams=[]
    for r in range(2):
        name=torch.cuda.get_device_name(r)
        assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in name
        streams.append(torch.cuda.Stream(device=r))
        print('device',r,name,'torch',torch.__version__,flush=True)
    assert sha(REF/'libmixed2.so')=='a33aebd8059a2deba9154415e96e76672fd0070675f4d9fbd9039630f8604019'
    assert sha(REF/'route75.so')=='0eacb04540732c363abc2b39982dd45db0744c3ad08056bfa7f2a61b27f718e1'
    torch.ops.load_library(str(REF/'.build/site/vllm/_C_stable_libtorch.abi3.so'))
    lib=ct.CDLL(str(REF/'libmixed2.so'));su=ct.CDLL(str(BASE/'sum.so'))
    route=op(ct.CDLL(str(REF/'route75.so')),'prepare_joint',[P]*7+[I,P])
    maskroute=op(su,'prepare_mask12',[P]*7+[I,P])
    proj=[P]*3+[I]+[P]*8+[I,P]
    w13=op(lib,'w13',proj);w2=op(lib,'w2',proj)
    sum8=op(lib,'combine',[P]*6);sum12=op(su,'sum12_launch',[P]*7+[I,P])
    if which!='sum':
        me=ct.CDLL(str(BASE/(which+'.so')))
        m13=op(me,'w13x',proj);m2=op(me,'w2x',proj)
    return streams

@dataclass(frozen=True)
class Variant:
    name:str='H11K'
    mix13:int=0
    mix2:int=0
    sumchoice:int=0
    @property
    def mask(self):return self.sumchoice//10000==2

def load(tag,r):
    d=SAMPLES/f'sample-{tag}-{r}'
    sizes=[256,256,1024,256,32768,32768,268435456,4194304,134217728,2097152]
    values=[np.fromfile(d/str(i),dtype='u1') for i in range(16)]
    assert [i.nbytes for i in values[:10]]==sizes
    ids=values[0].view('i4').reshape(8,8)
    assert (ids>=0).all() and (ids<256).all() and all(len(set(row))==8 for row in ids)
    fmt=values[2].view('i4')
    backup=int(np.flatnonzero(fmt<0)[0])
    offset=int((d/'offset').read_text())
    slot=values[3].view('i4')[fmt[ids.ravel()]<0]+offset
    assert slot.min()>=0 and slot.max()<256
    result=[torch.from_numpy(a).cuda() for a in values]
    return (result,offset,backup)

def alloc():
    return dict(plan=new_raw((64,4)),cnt=new_raw(6),logical=new_raw(64),stats=new_raw(3),
                original=new_raw(64),w13=f16((64,512)),act=f16((64,256)),w2=f16((64,2048)),sum=f16((8,2048)))

def run(x,y,stt,v,part,trace=False):
    data,off,backup=x
    p=[t.data_ptr() for t in data];b={k:z.data_ptr() for k,z in y.items()}
    plan=(b['plan'],b['cnt'],p[3],off)
    if part in ('full','tail','join'):
        check((maskroute if v.mask else route)(p[0],p[2],b['logical'],b['original'] if trace else 0,b['plan'],b['cnt'],b['stats'],backup,stt))
    if part in ('full','w13'):
        check((m13 if v.mix13 else w13)(*plan,p[4],p[6],p[7],p[10],p[11],p[12],b['w13'],b['w13'],v.mix13 or 4,stt))
    if part=='full':torch.ops._C.silu_and_mul(y['act'],y['w13'])
    if part in ('full','w2'):
        check((m2 if v.mix2 else w2)(*plan,b['act'],p[8],p[9],p[13],p[14],p[15],p[1],b['w2'],v.mix2 or 21,stt))
    if part in ('full','tail','sum'):
        if v.sumchoice:check(sum12(p[0],p[2],b['logical'],b['cnt'],p[1],b['w2'],b['sum'],v.sumchoice,stt))
        else:check(sum8(p[0],p[2],p[1],b['w2'],b['sum'],stt))

def verify(a,b,phase='full'):
    n=int(a['cnt'][0])
    assert n==int(b['cnt'][0])
    for key in ('logical','original','stats'):
        assert torch.equal(a[key],b[key]),(key,phase)
    assert torch.equal(a['plan'][:n],b['plan'][:n])
    for name in (['w13','act','w2','sum'] if phase=='full' else ['sum']):
        assert a[name].isfinite().all() and torch.equal(a[name].view(torch.int16),b[name].view(torch.int16)),(name,phase)
    return n

def edges(stream,vs):
    # Independent class/padding tests. Invalid route slots contain NaN, which the sum must skip.
    rng=np.random.default_rng(12875)
    for it in range(20):
        ids=np.asarray([rng.choice(256,8,replace=False) for _ in range(8)],dtype='i4')
        fmt=np.arange(256,dtype='i4')
        if it%4==0:fmt.fill(-1)
        elif it%4==1:
            ids%=128;ids=np.asarray([rng.choice(128,8,replace=False) for _ in range(8)],dtype='i4');fmt[128:]=-1
        else:fmt[rng.random(256)<.71]=-1
        if it>=4:ids[rng.random((8,8))<.2]=(-1 if it%2 else 256)
        if it in (12,19):ids.fill(-1)
        backup=int(np.flatnonzero(fmt<0)[0])
        probs=rng.random((8,8),dtype='f4')
        probs[:,::4]=0
        if it%3==0:probs[0,0]=-0.
        y=rng.uniform(-.9,.9,(64,2048)).astype('f2')
        y[:,:16]=-0.;y[:,-16:]=np.finfo('f2').smallest_subnormal
        y[((ids<0)|(ids>=256)).ravel()]=np.nan
        x=([torch.from_numpy(t).cuda() for t in (ids,probs,fmt,ids)],0,backup)
        out=alloc();out['w2']=torch.from_numpy(y).cuda()
        tmp=alloc();tmp['w2']=out['w2']
        run(x,out,stream.cuda_stream,vs[0],'tail',True)
        for v in vs[1:]:
            tmp['stats'].zero_()
            run(x,tmp,stream.cuda_stream,v,'tail',True)
            verify(out,tmp,'tail')
    print('edge tests',stream.device,len(vs)-1,20,'bitdiff 0',flush=True)

def capture(s,fn,inner):
    for _ in range(2):fn()
    s.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=s):
        for _ in range(inner):fn()
    for _ in range(3):g.replay()
    s.synchronize()
    return g

class Pair:
    def __init__(self,src,streams,vs,results):
        self.src=src;self.streams=streams;self.data={};self.out={}
        k,tag=src.split('-')
        self.k=int(k)
        assert vs[0].name=='H11K'
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                x=self.data[r]=load(tag,r)
                for v in vs:
                    y=self.out[r,v.name]=alloc()
                    run(x,y,s.cuda_stream,v,'full',True)
                    s.synchronize()
                    n=verify(self.out[r,'H11K'],y)
                    results.append(dict(k=int(k),gpu=r+3,variant=v.name,unique=n,bitdiff=0))
                s.synchronize()
    def test(self,vs,part,rounds,inner,repeats,seed,stage):
        graph={}
        for r,s in enumerate(self.streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                for v in vs:
                    y=self.out[r,v.name]
                    graph[r,v.name]=capture(s,lambda:run(self.data[r],y,s.cuda_stream,v,part),inner)
                    if part in ('full','tail','sum'):
                        a=self.out[r,'H11K']
                        assert torch.equal(a['sum'].view(torch.int16),y['sum'].view(torch.int16)),v.name
        self.timing=[]
        def sample(label):
            ev=[]
            for r,s in enumerate(self.streams):
                with torch.cuda.device(r),torch.cuda.stream(s):
                    g=graph[r,label]
                    g.replay()
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(repeats):g.replay()
                    end.record()
                    ev.append((start,end))
            measured=[]
            for r,(a,b) in enumerate(ev):
                b.synchronize()
                measured.append(a.elapsed_time(b)*1000/(inner*repeats))
            return measured
        rand=random.Random(seed+self.k)
        for i in range(rounds):
            candidates=[v.name for v in vs[1:]]
            rand.shuffle(candidates)
            if stage=='verify':
                for label in candidates:
                    seq=['H11K',label,label,'H11K']
                    if rand.randrange(2):seq=[label,'H11K','H11K',label]
                    row=[sample(x) for x in seq]
                    for r in range(2):
                        a,b=[st.mean(row[z][r] for z in range(len(row)) if seq[z]==key) for key in ['H11K',label]]
                        self.timing.append(dict(k=self.k,stage=stage,op=part,gpu=3+r,variant=label,rep=i,base=a,us=b,saved=a-b))
            else:
                seq=candidates[:]
                seq.insert(rand.randrange(len(seq)+1),'H11K')
                values={x:sample(x) for x in seq}
                for label in candidates:
                    for r in range(2):
                        a,b=values['H11K'][r],values[label][r]
                        self.timing.append(dict(k=self.k,stage=stage,op=part,gpu=3+r,variant=label,rep=i,base=a,us=b,saved=a-b))
        graph.clear()
        return self.timing

def summary(rows):
    results=[]
    for key in sorted({(x['k'],x['gpu'],x['stage'],x['op'],x['variant']) for x in rows}):
        k,g,stage,op,label=key
        records=[x for x in rows if (x['k'],x['gpu'],x['stage'],x['op'],x['variant'])==key]
        b,t,d=[st.median(r[z] for r in records) for z in ('base','us','saved')]
        results.append(dict(k=k,gpu=g,stage=stage,op=op,variant=label,base_us=b,candidate_us=t,saved_us=d,wins=sum(x['saved']>0 for x in records),rounds=len(records)))
    return results

def scores(avg,op,stage):
    a=[r for r in avg if r['op']==op and r['stage']==stage]
    result={}
    for name in sorted({r['variant'] for r in a}):
        z=[r for r in a if r['variant']==name]
        assert len(z)==6
        save=[r['saved_us'] for r in z]
        result[name]=dict(median=st.median(save),floor=min(save),wins=sum(r['wins'] for r in z),rounds=sum(r['rounds'] for r in z),positive=sum(x>0 for x in save),minwins=min(r['wins'] for r in z))
    return result
