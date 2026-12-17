"""Replay archived 8x8 expert IDs through opt838 + native Seppia LRU versus a fused variant.
No model execution. Run using stage4.py under the private two-device gate.
"""
import ctypes as ct,json,sys,time
from pathlib import Path
from dataclasses import dataclass
from statistics import median
import torch,numpy as np
import bench as B
import cache_cpu as C
from keep_runtime import Keep,P,I,op,RUNTIME_SHA
from bench import check,BASE,REF,SAMPLES,csvfile
LAYERS=range(1,39)
CHUNKS=((6,1048576),(8,524288),(7,16384),(9,8192))
OUT=672  # 4-byte words, fixed alignment per row
OFF=(0,64,128,192,256,320,576,582,588)
PROB,IDS,SRC,LOGICAL,ORIGINAL,TASKS,COUNT,STATS,MAPPED=OFF
@dataclass(frozen=True)
class Mode:
    mode:int
    @property
    def name(self):return 'keep'+str(self.mode) if self.mode else 'H11K'
MODES=[Mode(i) for i in range(9)]

def logits(seq):
    x=np.full((*seq.shape[:-1],256),-16,dtype='f2')
    np.put_along_axis(x,seq,np.arange(8,0,-1,dtype='f2'),axis=-1)
    return x

def verify(y,ref,key):
    if torch.equal(y,ref):return
    i=tuple((y!=ref).nonzero()[0].tolist())
    raise RuntimeError(('mismatch',key,i,y[i].item(),ref[i].item()))

class Buffers:
    def __init__(self,r,which,src,u):
        self.base=r*80+which*40
        self.meta=B.new_raw((40,2048))
        self.planes=[torch.zeros((int(C.SLOTS[1:39].max()),n),device='cuda',dtype=torch.uint8)
                        for _,n in CHUNKS]
        for l in LAYERS:
            u.bind(self.base+l,self.meta[l],int(C.SLOTS[l]),src,self.planes)
    def reset(self):
        for d in self.planes:d.zero_()

class Rank:
    def __init__(self,r,s,api):
        self.r=r;self.s=s
        d=SAMPLES/f'sample-jsonedit-{r}'
        self.src=[]
        for i,n in CHUNKS:
            a=np.fromfile(d/str(i),dtype='u1').reshape(256,n)
            self.src.append(torch.from_numpy(a).pin_memory())
        self.side=[Buffers(r,i,self.src,api) for i in range(2)]

class X:
    def __init__(self,rank,values,start,fmt=C.FMTS,backup=C.DEFAULT,pad=None,renorm=True,trace=True,layers=LAYERS):
        self.x=torch.from_numpy(values).cuda()
        self.start=torch.from_numpy(start).cuda()
        self.fmt=torch.from_numpy(fmt).cuda()
        self.pad=None if pad is None else torch.from_numpy(pad).cuda()
        self.r=rank
        self.n=len(values)
        self.trace=trace
        self.a=[]
        assert values.shape==(self.n,40,8,256) and values.dtype==np.float16 and values.flags.c_contiguous
        assert fmt.shape==(40,256) and fmt.dtype==np.int32 and fmt.flags.c_contiguous
        assert pad is None or pad.shape==(self.n,40,8) and pad.dtype==bool
        for i in range(self.n):
            for l in layers:
                idx=i*40+l
                self.a.append((idx,l,self.x.data_ptr()+idx*4096,int(renorm),
                              self.pad.data_ptr()+idx*8 if pad is not None else None,
                              self.fmt.data_ptr()+l*1024,int(backup[l])))
    def output(self,which):
        return Y(self,which)
class Y:
    def __init__(self,x,which):
        self.t=x.r.side[which]
        self.out=B.new_raw((x.n,40,OUT))
        self.calls=[]
        for idx,l,xp,renorm,pad,fmt,backup in x.a:
            b=self.out.data_ptr()+idx*OUT*4
            pp,ii,src,logical,orig,task,n,stats,mapped=(b+4*a for a in OFF)
            self.calls.append(((xp,pp,ii,src,renorm,pad,fmt,logical,orig if x.trace else 0,task,n,stats,backup),
                          self.t.base+l,logical,mapped))
    def reset(self):
        self.out.zero_();self.t.reset()
    def compare(self,ref,label):
        verify(self.out,ref.out,(label,'route'))
        verify(self.t.meta,ref.t.meta,(label,'metadata'))
        for i,(dst,other) in enumerate(zip(self.t.planes,ref.t.planes)):
            verify(dst,other,(label,'plane',i))

def run(x,y,stt,v,part=None,trace=False):
    # Both sides restore the same 320 KiB metadata snapshot once per graph, never per layer.
    # This fixed cost is present in both absolute event times. Only paired deltas are interpreted.
    y.t.meta.copy_(x.start)
    if not v.mode:
        for args,table,logical,mapped in y.calls:
            check(select(*args,838,stt))
            check(api.ref(table,logical,mapped,stt))
    elif v.mode<=2:
        for args,table,_,mapped in y.calls:
            check(api.call(*args,table,mapped,v.mode,stt))
            check(api.fill(table,stt))
    else:
        for args,table,_,mapped in y.calls:check(api.call(*args,table,mapped,v.mode,stt))

def compare_all(x,tag,after=None,seq=None,mapping=None):
    ref=x.output(0);alt=x.output(1)
    ref.reset()
    stream=x.r.s.cuda_stream
    run(x,ref,stream,MODES[0])
    x.r.s.synchronize()
    if after is not None:
        verify(ref.t.meta,torch.from_numpy(after).cuda(),(tag,'CPU metadata'))
        verify(ref.out[:,1:39,IDS:IDS+64],torch.from_numpy(seq[:,1:39]).cuda().reshape(x.n,38,64),(tag,'CPU ID'))
        verify(ref.out[:,1:39,MAPPED:MAPPED+64],torch.from_numpy(mapping[:,1:39]).cuda(),(tag,'CPU map'))
    else:
        # Distinct expert-byte rows and physical slots even if several logical requests repeat.
        l=1
        meta=ref.t.meta[l].cpu().numpy()
        misses=int(meta[C.STAT[l]-64+2]);q=C.ROUND[l]
        if misses:
            jobs=meta[256+3*q:256+3*q+misses]
            dest=meta[256+2*q:256+2*q+misses]
            assert len(np.unique(dest))==misses and dest.min()>=0 and dest.max()<C.SLOTS[l]
            assert len(np.unique(jobs))==misses and jobs.min()>=0 and jobs.max()<256
            for src,dst in zip(x.r.src,ref.t.planes):
                observed=dst[torch.from_numpy(dest.astype('i8')).cuda()].cpu().numpy()
                assert np.array_equal(observed,src.numpy()[jobs]),(tag,'original byte copy')
    for v in MODES[1:]:
        alt.reset()
        run(x,alt,stream,v)
        x.r.s.synchronize()
        alt.compare(ref,(tag,v.name))
    return ref

def stress(rank):
    l=1;n=int(C.SLOTS[l]);q=int(C.ROUND[l])
    assert n<=192
    for i,tag in enumerate(('all64','several','one','none','missing_fallback','hit_fallback','empty',
                             'wrapped','padded','partial','ties','nonfinite','reduced_live')):
        ids=np.zeros((1,40,8,8),dtype='i4')
        fmt=np.full_like(C.FMTS,-1)
        backup=C.DEFAULT.copy()
        backup[l]=8
        ids[0,l]=np.arange(64).reshape(8,8)
        m=C.seed()
        t=m[l];t[:256]=-1;t[256:256+n]=-1
        live=64 if tag=='reduced_live' else n
        t[C.STAT[l]-64+3]=live
        owners=np.arange(64,64+live)
        if tag in ('several','wrapped'):owners=np.arange(9,9+live)
        if tag=='one':owners=np.arange(1,1+live)
        if tag in ('none','hit_fallback'):owners=np.arange(live)
        if tag=='empty':owners=owners[:24]
        t[owners]=np.arange(len(owners));t[256:256+len(owners)]=owners
        if tag=='wrapped':
            t[C.STAT[l]-64]=-1
            t[256+q:256+q+live]=np.arange(live)-4
        if tag.endswith('fallback'):
            ids[0,l]=np.broadcast_to(np.arange(8),(8,8))
            fmt[l,:8]=np.arange(8)
        pad=np.zeros((1,40,8),dtype=bool)
        if tag=='padded':pad[0,l]=True
        if tag=='partial':pad[0,l,::2]=True
        inp=logits(ids)
        if tag=='ties':inp[0,l]=0
        if tag=='nonfinite':inp[0,l,0]=np.nan;inp[0,l,2]=np.inf;inp[0,l,4:7,:8]=-np.inf
        x=X(rank,inp,m,fmt,backup,pad,i%3!=0,i%2==0,[l])
        y=compare_all(x,tag)
        miss=int(y.t.meta[l,C.STAT[l]-64+2])
        exp=dict(all64=64,several=9,one=1,none=0,missing_fallback=1,hit_fallback=0,empty=64,
                wrapped=9,padded=1,partial=32,ties=8,reduced_live=64)
        if tag in exp:assert miss==exp[tag],(tag,miss)
    print('GPU',rank.r+3,'edge tests',i+1,'x8 modes outputs, metadata, planes bitdiff 0',flush=True)
    return i+1

def benchmark(ranks,seq,start,k,key,vs,opname,rounds,inner):
    c=B.Pair.__new__(B.Pair)
    c.streams=[u.s for u in ranks];c.out={};c.data={}
    c.k=k*100+key
    for r,rank in enumerate(ranks):
        with torch.cuda.device(r),torch.cuda.stream(rank.s):
            x=c.data[r]=X(rank,logits(seq),start,trace=False)
            a=x.output(0);b=x.output(1)
            for v in vs:c.out[r,v.name]=a if not v.mode else b
    rows=c.test(vs,opname,rounds,inner,1,221670,'verify')
    # One denominator per window, independent of graph length.
    for z in rows:
        for name in ('base','us','saved'):z[name]/=len(seq)
    return rows

def details(items,limit=1):
    d=[x['saved_us'] for x in items]
    assert len(d)>=limit
    return dict(median_us=median(d),min_us=min(d),wins=sum(x['wins'] for x in items),
                trials=sum(x['rounds'] for x in items),positive=sum(x>0 for x in d),pairs=len(d))

def main(dest):
    global select,api
    t=time.monotonic()
    assert __debug__
    streams=B.init('sum')
    B.run=run
    select=op(ct.CDLL(str(BASE/'opt.so')),'select12_call',[P]*4+[I]+[P]*7+[I,I,P])
    runtime=ct.CDLL(str(Path((REF/'runtime').read_text().strip())/'libstage.so'))
    api=Keep(BASE/'keep8.so',runtime)
    ranks=[]
    raw=[];cases=[];tests=[];context={}
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            rank=Rank(r,s,api)
            ranks.append(rank)
            edges=stress(rank)
    for k in (128,256,512):
        seq,states,m,mapped,cho=C.scenarios(k)
        assert len(seq)==192
        context[k]=(seq,states,m,cho)
        for r,rank in enumerate(ranks):
            with torch.cuda.device(r),torch.cuda.stream(rank.s):
                x=X(rank,logits(seq),states[0])
                y=compare_all(x,k,states[-1],seq,mapped)
                assert int((y.t.meta[C.IDX,C.STAT+2]).sum())==int(m.sum())
                tests.append(dict(k=k,gpu=r+3,modes=8,edge_cases=edges,windows=len(seq),layers=len(seq)*38,
                   misses=int(m.sum()),miss_layers=int((m>0).sum()),id_diff=0,logical_diff=0,probability_bitdiff=0,
                   route_bitdiff=0,metadata_bitdiff=0,weight_and_scale_bitdiff=0))
                del x,y
        csvfile(dest/'checks.csv',tests)
        print(k,'CPU metadata and maps, 8 modes per GPU x',38*len(seq),'bitdiff 0',
                'GPU runs done, elapsed',round(time.monotonic()-t,2),flush=True)
        for key,(idx,kind) in enumerate(zip(cho,('cold','hit','one','heavy'))):
            cases.append(dict(k=k*100+key,archive=k,start=idx,windows=1,kind=kind,misses=int(m[idx].sum()),
                               miss_layers=int((m[idx]>0).sum())))
            raw.extend(benchmark(ranks,seq[idx:idx+1],states[idx],k,key,MODES,kind,7,3 if kind=='hit' else 1))
            csvfile(dest/'raw.csv',raw)
            csvfile(dest/'cases.csv',cases)
            print(k,kind,'elapsed',round(time.monotonic()-t,2),flush=True)
    stats=B.summary(raw)
    screen={v.name:{part:details([x for x in stats if x['variant']==v.name and x['op']==part],6)
           for part in ('cold','hit','one','heavy')} for v in MODES[1:]}
    def value(v):
        a=screen[v.name]
        return .44*a['hit']['median_us']+.44*a['one']['median_us']+.06*a['cold']['median_us']+.06*a['heavy']['median_us']
    finalists=[MODES[0],max(MODES[1:3],key=value),max(MODES[3:],key=value)]
    print('finalists',[(v.name,round(value(v),3)) for v in finalists[1:]],flush=True)
    # Previously untouched *timing* segments spanning rise and steady state. Never reuse sampled windows.
    for k,(seq,states,m,cho) in context.items():
        starts=[i for i in range(1,len(seq)-23) if not any(i<=j<i+24 for j in cho)]
        starts=[min(starts),max(starts)]
        assert starts[1]-starts[0]>=24
        for key,idx in enumerate(starts,4):
            q=m[idx:idx+24]
            cases.append(dict(k=k*100+key,archive=k,start=idx,windows=24,kind='sequence',
                     misses=int(q.sum()),miss_layers=int((q>0).sum())))
            raw.extend(benchmark(ranks,seq[idx:idx+24],states[idx],k,key,finalists,'sequence',7,1))
            csvfile(dest/'raw.csv',raw)
            csvfile(dest/'cases.csv',cases)
            print(k,'24 windows starting at',idx,'misses',int(q.sum()),'elapsed',round(time.monotonic()-t,2),flush=True)
    # The last 256 archive row is the global maximum in all 7,086 archived windows.
    # Its 24 replacements are deliberately excluded from the earlier model-selection timings.
    trail=np.load(C.PERF/'tp2-sm75-1213/T256/routes.npy',mmap_mode='r')
    start=C.seed()
    for entry in trail[:-1]:C.step(start,entry.astype('i4'))
    after=start.copy();seq=trail[-1:].astype('i4')
    peak,pm=C.step(after,seq[0])
    assert len(trail)==2509 and int(peak.sum())==24
    for rank in ranks:
        with torch.cuda.device(rank.r),torch.cuda.stream(rank.s):
            compare_all(X(rank,logits(seq),start),'peak',after,seq,pm[None])
    cases.append(dict(k=25606,archive=256,start=len(trail)-1,windows=1,kind='peak',misses=24,
                      miss_layers=int((peak>0).sum())))
    raw.extend(benchmark(ranks,seq,start,256,6,finalists,'peak',9,1))
    csvfile(dest/'raw.csv',raw);csvfile(dest/'cases.csv',cases)
    stats=B.summary(raw);csvfile(dest/'summary.csv',stats)
    hold={v.name:details([x for x in stats if x['variant']==v.name and x['op']=='sequence'],12)
          for v in finalists[1:]}
    tail={v.name:details([x for x in stats if x['variant']==v.name and x['op']=='peak'],2) for v in finalists[1:]}
    allowed=[]
    for v in finalists[1:]:
        s=screen[v.name];u=hold[v.name]
        # Never choose a potentially expensive inline copy just for the all-hit path.
        if (tail[v.name]['median_us']>=-100 and u['median_us']>=6 and u['min_us']>=-4 and u['positive']>=11 and u['wins']>=.78*u['trials']
            and min(s[k]['median_us'] for k in s)>=-18 and s['hit']['median_us']>0):allowed.append(v)
        print(v.name,'single medians',{p:round(x['median_us'],3) for p,x in s.items()},'sequence',u,'peak',tail[v.name],flush=True)
    pick=max(allowed,key=lambda v:hold[v.name]['median_us'],default=None)
    choice=dict(mode=pick.mode if pick else 0,stage='keep8',reference='opt838+Seppia remap64/fill68',
       runtime=RUNTIME_SHA,source_sha=B.sha(BASE/'keep8.cu'),binary_sha=B.sha(BASE/'keep8.so'),
       screen=screen,sequence=hold,peak=tail,elapsed_sec=time.monotonic()-t)
    (dest/'choice.json').write_text(json.dumps(choice,indent=2)+'\n')
    print('selected',choice['mode'],'elapsed',round(choice['elapsed_sec'],2),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]))
