"""Short 40-layer router projection and live postprocessing. Run via gatepass.py only."""
import sys,ctypes as ct,time,json,os,statistics as st
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import bench as B
from bench import BASE,REF,ROOT,PERF,P,I,check,op,csvfile
from keep_runtime import Keep
import cache_cpu as L
from gen_gate16 import variants
from word_base import config
os.environ.update(PERF11=str(PERF),BASE11=str(REF))
sys.path.insert(0,str(ROOT/'reports/H11-tests/compute'))
import core
TAGS=[128,256,512]
STRIDES=((6,1048576),(8,524288),(7,16384),(9,8192))
OUT=672
PROB,IDS,SRC,LOGICAL,ORIGINAL,TASKS,COUNT,STATS,MAPPED=(0,64,128,192,256,320,576,582,588)

@dataclass(frozen=True)
class Mode:
    code:int
    flip:int
    warps:int
    depth:int
    cache:int
    @property
    def name(self):
        return f'g{self.code}' if self.code else 'H11K'
ALL=[Mode(0,0,0,0,0)]+[Mode(*item) for item in variants()]

def exact(a,b,label):
    if a.dtype==torch.float16:a=a.view(torch.int16)
    if b.dtype==torch.float16:b=b.view(torch.int16)
    if torch.equal(a,b):return
    ix=tuple((a!=b).nonzero()[0].tolist())
    raise RuntimeError(('bitdiff',label,ix,a[ix].item(),b[ix].item()))

def matrix(layer):
    x=core.weight(layer,'mlp.gate')
    assert x.shape==(256,2048)
    return torch.from_numpy(core.bf16_to_f16[x]).contiguous().cuda()

class Rank:
    def __init__(self,r,s):
        self.r=r;self.s=s
        self.x=core.load_x(r)
        self.w=[matrix(l) for l in range(40)]
        self.meta=B.new_raw((40,2048))
        self.fmt=torch.from_numpy(L.FMTS).cuda()
        self.start=[]
        self.p=torch.empty((8,8,256),dtype=torch.float16,device='cuda')
        self.pointers=[]
        if keep:
            d=B.SAMPLES/f'sample-jsonedit-{r}'
            self.src=[torch.from_numpy(np.fromfile(d/str(i),dtype='u1').reshape(256,n)).pin_memory() for i,n in STRIDES]
            self.dst=[torch.empty((int(L.SLOTS[1:39].max()),n),device='cuda',dtype=torch.uint8) for _,n in STRIDES]
            for l in range(1,39):api.bind(40*r+l,self.meta[l],int(L.SLOTS[l]),self.src,self.dst)
    def cases(self):
        actual=[(x,w) for x in self.x for w in self.w]
        assert len(actual)==120 and all(x.shape==(8,2048) and w.shape==(256,2048) and
              x.dtype==w.dtype==torch.float16 and x.is_contiguous() and w.is_contiguous() for x,w in actual)
        probes=[]
        for j in range(32):
            x=torch.randn_like(self.x[0])
            x.mul_(2**(-16+j%20))
            probes.append((x,self.w[(13*j)%40]))
        for z in (0.,-0.,2**-24,-2**-24,2**-12,-2**-12,1.,-.25):
            x=torch.full_like(self.x[0],z)
            probes.append((x,self.w[0]));probes.append((x,self.w[39]))
        for j in (0,1,7,8,15,16,31,32,63,64,127,128,254,255):
            x=torch.zeros_like(self.x[0])
            x[:,j::256]=1.;x[:,((j+1)%256)::256]=-.5
            probes.append((x,self.w[j%40]))
        # Stress exact split rounding, cancellation, signed tiny values and order.
        for j in range(24):
            x=torch.randn_like(self.x[0])
            w=torch.randn_like(self.w[0]);w.mul_(.0625)
            if j<8:
                x=x[:,:256].repeat(1,8)
                w=w[:,:256].repeat(1,8)
                w.view(256,8,256)[:,1::2,:].neg_()
            elif j<16:
                x.fill_(1)
                w.zero_()
                w[:,::256]=torch.tensor([1024.,2**-8,-1024.,-.003,16.,.0006,-16.,2**-14],
                                        dtype=torch.float16,device='cuda').roll(j-8)
            else:
                x.mul_(2**(j-23));w.mul_(2**(20-j))
            probes.append((x,w))
        return actual,probes

def compare_projections(rank,dest,checks,begin):
    actual,stress=rank.cases();tests=actual+stress
    n=len(tests);main=len(actual)
    y=torch.empty((len(ALL)-1,n,8,256),device='cuda',dtype=torch.float16)
    ref=torch.stack([torch.nn.functional.linear(x,w) for x,w in tests])
    assert bool(torch.isfinite(ref).all())
    stt=rank.s.cuda_stream
    ptr=rank.p.data_ptr()
    inputs=[(x.data_ptr(),w.data_ptr()) for x,w in tests]
    for v,z in zip(ALL[1:],y):
        for i,(xp,wp) in enumerate(inputs):
            check(call(xp,wp,z.data_ptr()+i*4096,ptr if v.warps<8 else None,v.code,stt))
    bad=(ref[None].view(torch.int16)!=y.view(torch.int16)).sum((2,3)).cpu().numpy()
    survivors=set()
    for j,v in enumerate(ALL[1:]):
        row=dict(gpu=rank.r+3,variant=v.name,**vars(v),real_matrices=main,stress_matrices=len(stress),
                 real_logit_count=main*2048,stress_logit_count=len(stress)*2048,
                 real_bitdiff=int(bad[j,:main].sum()),stress_bitdiff=int(bad[j,main:].sum()),
                 first_failed=int(np.flatnonzero(bad[j])[0]) if bad[j].any() else -1)
        checks.append(row)
        if not bad[j].any():survivors.add(v.code)
    csvfile(dest/'projection.csv',checks)
    csvfile(dest/f'matrix-{rank.r+3}.csv',[dict(case=i,group='real' if i<main else 'stress',
            **{v.name:int(bad[j,i]) for j,v in enumerate(ALL[1:])}) for i in range(n)])
    print('GPU',rank.r+3,'actual/stress',main,len(stress),'eligible',len(survivors),'min bitdiff',
          int(bad[:,:main].sum(1).min()),int(bad[:,main:].sum(1).min()),'elapsed',round(time.monotonic()-begin,2),flush=True)
    return survivors

def output(rank):
    return dict(words=B.new_raw((40,OUT)),logits=torch.empty((40,8,256),dtype=torch.float16,device='cuda'),
                live=[None]*40)

def pointers(rank,y):
    base=y['words'].data_ptr()
    result=[]
    for l,w in enumerate(rank.w):
        pp,ii,src,logical,orig,task,n,stats,mapped=(base+4*(l*OUT+a) for a in
                 (PROB,IDS,SRC,LOGICAL,ORIGINAL,TASKS,COUNT,STATS,MAPPED))
        args=pp,ii,src,1,None,rank.fmt.data_ptr()+l*1024,logical,None,task,n,stats,int(L.DEFAULT[l])
        result.append((l,w,w.data_ptr(),y['logits'].data_ptr()+4096*l,args,mapped))
    return result

def project(x,y,stt,v,part,trace=False):
    rank,src,start=x
    if keep and part=='route':rank.meta.copy_(start)
    xp=src.data_ptr();pp=rank.p.data_ptr() if v.warps<8 else None
    for l,w,wp,z,args,mapped in y['args']:
        if v.code:
            check(call(xp,wp,z,pp,v.code,stt))
        else:
            # F.linear is the current GateLinear fallback for SM75 FP16, 8x2048 @ 256x2048.
            # Retain all native output addresses throughout this graph's lifetime.
            y['live'][l]=torch.nn.functional.linear(src,w)
            z=y['live'][l].data_ptr()
        if part!='route':continue
        if l in (0,39):
            check(select(z,*args,138,stt))
        elif keep:
            table=40*rank.r+l
            check(api.call(z,*args,table,mapped,keep,stt))
            if keep<=2:check(api.fill(table,stt))
        else:check(select(z,*args,838,stt))

def input_for(rank,i):
    x=rank.x[i]
    if not keep:return (rank,x,None),None
    # Compute the real gate decisions on this archive and all layers first.
    # Touch them once to isolate the arithmetic and avoid re-timing the PCIe transfers.
    y=output(rank);ids=y['words']
    for l,w,_,z,args,m in pointers(rank,y):
        logits=torch.nn.functional.linear(x,w)
        check(select(logits.data_ptr(),*args,838,rank.s.cuda_stream))
    raw=ids[:,IDS:IDS+64].cpu().numpy().reshape(40,8,8)
    state=L.seed()
    L.step(state,raw)
    start=state.copy()
    misses,_=L.step(state,raw)
    assert not misses.any()
    return (rank,x,torch.from_numpy(start).cuda()),torch.from_numpy(state).cuda()

def measure(ranks,indices,vs,part,rounds,stage,dest,t0):
    observations=[];checks=[]
    B.run=project
    try:
        for i in indices:
            c=B.Pair.__new__(B.Pair);c.k=TAGS[i];c.streams=[rank.s for rank in ranks];c.out={};c.data={}
            for rank in ranks:
                r=rank.r
                with torch.cuda.device(r),torch.cuda.stream(rank.s):
                    x,after=input_for(rank,i)
                    c.data[r]=x
                    for v in vs:
                        y=output(rank)
                        y['args']=pointers(rank,y)
                        c.out[r,v.name]=y
                        project(x,y,rank.s.cuda_stream,v,part,True)
                        if v==ALL[0]:
                            reference=torch.stack(y['live'])
                            fields=y['words']
                        else:
                            exact(y['logits'],reference,(i,r,v.name,'logits'))
                            exact(y['words'],fields,(i,r,v.name,'routing'))
                        if keep and part=='route':exact(rank.meta,after,(i,r,v.name,'LRU'))
                        checks.append(dict(k=TAGS[i],gpu=r+3,variant=v.name,phase=part,bitdiff=0))
            observations.extend(c.test(vs,part,rounds,1,1,994131,stage))
            # Also compare post-graph logits for each variant. Counts accumulate during timing;
            # only the user-visible logit values are checked at this point.
            for rank in ranks:
                with torch.cuda.device(rank.r),torch.cuda.stream(rank.s):
                    ref=torch.stack(c.out[rank.r,'H11K']['live'])
                    for v in vs[1:]:
                        exact(c.out[rank.r,v.name]['logits'],ref,(TAGS[i],rank.r,v.name,'captured logits'))
            print(stage,part,TAGS[i],len(vs),'bitdiff 0 elapsed',round(time.monotonic()-t0,2),flush=True)
    finally:B.run=B.orig_run
    prefix=f'{stage}-{part}'
    csvfile(dest/f'{prefix}-checks.csv',checks)
    csvfile(dest/f'{prefix}-raw.csv',observations)
    stats=B.summary(observations)
    csvfile(dest/f'{prefix}-summary.csv',stats)
    return stats,observations

def score(stats,v):
    a=[q for q in stats if q['variant']==v.name]
    y=[x['saved_us'] for x in a]
    h=[q for q in a if q['k']!=128]
    return dict(median=st.median(y),floor=min(y),positive=sum(x>0 for x in y),wins=sum(x['wins'] for x in a),
        pairs=sum(x['rounds'] for x in a),hold_median=st.median([x['saved_us'] for x in h] or [0]),
        hold_wins=sum(x['wins'] for x in h),hold_pairs=sum(x['rounds'] for x in h))

def rank_score(stats,v):
    s=score(stats,v)
    return s['median']+.25*s['floor']
def valid(a):
    return (a['median']>=8 and a['floor']>0 and a['positive']==6 and a['wins']>=.78*a['pairs']
            and a['hold_median']>=8 and a['hold_wins']>=.78*a['hold_pairs'])

def main(dest):
    global call,select,api,keep
    t=time.monotonic()
    streams=B.init('sum')
    B.orig_run=B.run
    native=dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),
                fp16_reduced=str(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                fp16_acc=str(getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None)))
    print('torch reference',native,flush=True)
    settings=config()
    keep=settings['keep']
    api=Keep(BASE/'keep8.so',ct.CDLL(str(Path((REF/'runtime').read_text().strip())/'libstage.so')))
    call=op(ct.CDLL(str(BASE/'gate16.so')),'gate16_call',[P]*4+[I,P])
    select=op(ct.CDLL(str(BASE/'opt.so')),'select12_call',[P]*4+[I]+[P]*7+[I,I,P])
    checked=[];ranks=[]
    allowed={v.code for v in ALL[1:]}
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            torch.cuda.manual_seed(665522+r)
            rank=Rank(r,s);ranks.append(rank)
            allowed &= compare_projections(rank,dest,checked,t)
    if not allowed:
        csvfile(dest/'summary.csv',[dict(eligible=0,reason='bitdiff')])
        choice=dict(selected=None,native=native,r5=settings,elapsed_sec=time.monotonic()-t)
        (dest/'choice.json').write_text(json.dumps(choice,indent=2))
        print('No exact candidate. Original projection retained.',flush=True)
        return
    vs=[ALL[0]]+[v for v in ALL[1:] if v.code in allowed]
    screen,_=measure(ranks,[0],vs,'route',9,'screen',dest,t)
    order=sorted(vs[1:],key=lambda v:rank_score(screen,v),reverse=True)
    final=[vs[0]]+order[:2]
    for prop in (lambda v:v.warps==8,lambda v:v.warps<8,lambda v:v.flip==1,lambda v:v.flip==0):
        best=next((v for v in order if prop(v)),None)
        if best and best not in final:final.append(best)
    print('finalists',final,flush=True)
    alone,raw1=measure(ranks,[0,1,2],final,'projection',13,'verify',dest,t)
    route,raw2=measure(ranks,[0,1,2],final,'route',17,'verify',dest,t)
    csvfile(dest/'raw.csv',raw1+raw2);csvfile(dest/'summary.csv',alone+route)
    scores={}
    for v in final[1:]:
        a=score(alone,v);b=score(route,v)
        scores[v.name]=dict(config=vars(v),projection=a,route=b)
        print(v.name,'projection',round(a['median'],3),'route',round(b['median'],3),'min',
              round(b['floor'],3),'wins',b['wins'],'/',b['pairs'],flush=True)
    ok=[v for v in final[1:] if valid(scores[v.name]['route']) and valid(scores[v.name]['projection'])]
    best=max(ok,key=lambda v:scores[v.name]['route']['hold_median'],default=None)
    choice=dict(selected=best.name if best else None,native=native,r5=settings,scores=scores,elapsed_sec=time.monotonic()-t)
    (dest/'choice.json').write_text(json.dumps(choice,indent=2)+'\n')
    print('chosen',best,'elapsed',round(choice['elapsed_sec'],2),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
