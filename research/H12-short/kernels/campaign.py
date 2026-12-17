"""Repeatable rotating-window screens and paired complete-path checks. H12 merged arithmetic baseline."""
from bench import *
import bench as B
import sys
import cross
from dataclasses import dataclass
orig=B.run
STAGE=(12880,25620,51250)
@dataclass(frozen=True)
class Step(Variant):
    mix13:int=111
    mix2:int=6
    sumchoice:int=22128
    merged:int=100
    grouped:int=0

def check_inputs():
    for stage in ('merge','narrow','rate'):
        root=BASE/(stage+'-results')
        tags={}
        for line in (root/'pass.sha256').read_text().splitlines():
            sig,name=line.split()
            assert (BASE/name).resolve().is_relative_to(BASE)
            if name.endswith('.so'):assert sig==sha(BASE/name)
            tags[name]=sig
        assert stage+'.so' in tags
    for stage,variant in (('merge','m0_l0_f0_free'),('rate','free_share_s1')):
        assert json.loads((BASE/(stage+'-results/choice.json')).read_text())['selected']==variant

def init_campaign(output,grouped=False):
    global streams,banks,united,combined
    check_inputs()
    inputs=['campaign.py','merge.so','narrow.so','rate.so','sum.so','mem.so','gen_narrow.py']
    if grouped:inputs+=['combine.so','gen_combine.py']
    (output/'inputs.sha256').write_text(''.join(f'{sha(BASE/f)}  {f}\n' for f in inputs))
    streams=B.init('mem')
    orig13,orig2=B.m13,B.m2
    arg=[P]*3+[I]+[P]*8+[I,P]
    m=ct.CDLL(str(BASE/'narrow.so'))
    n13,n2=(op(m,a,arg) for a in ('w13x','w2x'))
    rate=op(ct.CDLL(str(BASE/'rate.so')),'w13rate',arg)
    united=op(ct.CDLL(str(BASE/'merge.so')),'merge13_call',[P]*3+[I]+[P]*9+[I,P])
    if grouped:combined=op(ct.CDLL(str(BASE/'combine.so')),'grouped_call',[P]*3+[I]+[P]*9+[I,P])
    def w13(*args):
        return (n13 if args[-2]>=20000 else rate if args[-2]>=100 else orig13)(*args)
    def w2(*args):
        return (n2 if args[-2]>=20000 else orig2)(*args)
    B.m13,B.m2=w13,w2
    banks=cross.snapshots(streams)
    print('Control',Step(),'merged SiLU arithmetic, W2 cache hints, 2x128 masked sum',flush=True)

def launch(x,y,stt,v,part,trace=False,marker=None):
    if marker:marker('start')
    orig(x,y,stt,v,'join',trace)
    if marker:marker('join')
    d,off,backup=x
    p=[t.data_ptr() for t in d];z={k:t.data_ptr() for k,t in y.items()}
    plan=(z['plan'],z['cnt'],p[3],off)
    if v.merged:
        check(united(*plan,p[4],p[6],p[7],p[10],p[11],p[12],z['act'],z['w13'] if trace else None,None,v.merged,stt))
        if marker:marker('merged13')
    else:
        orig(x,y,stt,v,'w13',trace)
        if marker:marker('w13')
        torch.ops._C.silu_and_mul(y['act'],y['w13'])
        if marker:marker('silu')
    if v.grouped:
        check(combined(*plan,z['act'],p[8],p[9],p[13],p[14],p[15],p[1],z['sum'],z['w2'] if trace else None,v.grouped,stt))
        if marker:marker('grouped2')
    else:
        orig(x,y,stt,v,'w2',trace)
        if marker:marker('w2')
        orig(x,y,stt,v,'sum',trace)
        if marker:marker('sum')

def verify(a,b,phase='full'):
    n=B.verify(a,b,phase)
    assert torch.equal(a['cnt'],b['cnt'])
    return n

def edges(vs,output,call=launch):
    rows=[]
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            data,off,backup=banks[r][0]
            assert off==0
            rnd=np.random.default_rng(12876)
            for n in (0,1,8,24,31,32,33,64):
                for split in (0,4,8):
                    raw=np.full(64,-1,dtype='i4')
                    if n>=8:raw[:]=np.arange(64)%n
                    elif n>0:raw[::8]=0
                    active=rnd.permutation(256)[:n]
                    raw[raw>=0]=active[raw[raw>=0]]
                    fmt=np.full(256,-1,dtype='i4')
                    chosen=active[np.arange(n)%8<split]
                    fmt[chosen]=np.arange(len(chosen))
                    slots=np.zeros(256,dtype='i4')
                    slots[active]=rnd.choice(160,n,replace=False)
                    probs=rnd.random(64,dtype=np.float32)
                    probs[raw<0]=0
                    if n>1:probs[::4]=0
                    src=data[:]
                    src[0],src[1],src[2],src[3]=[torch.from_numpy(a).cuda() for a in (raw,probs,fmt,slots[raw])]
                    case=(src,0,int(np.flatnonzero(fmt<0)[0]))
                    for v in vs:
                        t=alloc()
                        for key in ('w13','act','w2'):t[key].zero_()
                        call(case,t,s.cuda_stream,v,'full',True)
                        if v==vs[0]:target=t
                        assert verify(target,t)==n,(n,split,v.name)
                        prod=alloc()
                        for key in ('w13','act','w2'):prod[key].zero_()
                        call(case,prod,s.cuda_stream,v,'full',False)
                        assert torch.equal(target['sum'].view(torch.int16),prod['sum'].view(torch.int16))
                        rows.append(dict(gpu=r+3,n=n,nvslots=split,variant=v.name,bitdiff=0))
            print('Edge plans',r,len(vs),'24 per candidate, zero differences',flush=True)
    csvfile(output/'edge.csv',rows)

def screen(vs,output,call=launch,rounds=9):
    assert vs[0].name=='H11K'
    checks=[];timing=[]
    def chained(x,y,stt,v,part,trace=False):
        for d in x:call(d,y,stt,v,part,trace)
    for k,route,meta in cross.cases():
        if k not in STAGE:continue
        c=B.Pair.__new__(B.Pair);c.k=k;c.streams=streams;c.data={};c.out={}
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                x=c.data[r]=cross.bundle(route,banks[r])
                for v in vs:
                    c.out[r,v.name]=alloc()
                # Exact control over all 38 independent calls, followed by CUDA graph replay without audit stores.
                for d in x:
                    for v in vs:
                        t=c.out[r,v.name]
                        call(d,t,s.cuda_stream,v,'full',True)
                        verify(c.out[r,'H11K'],t)
                for v in vs:checks.append(dict(**meta,gpu=r+3,variant=v.name,bitdiff=0))
        B.run=chained
        try:timing.extend(c.test(vs,'full',rounds,1,1,51134,'screen'))
        finally:B.run=orig
        print('Screen',k,len(vs)-1,'variants',meta['unique'],'tasks OK',flush=True)
        csvfile(output/'screen-checks.csv',checks)
        csvfile(output/'screen-raw.csv',timing)
    items=summary(timing);csvfile(output/'screen-summary.csv',items)
    by=scores(items,'full','screen')
    ordered=sorted(vs[1:],key=lambda v:by[v.name]['median']+.20*by[v.name]['floor'],reverse=True)
    for v in ordered[:3]:print('Top',v.name,by[v.name],flush=True)
    return ordered,by

def final(vs,output,call=launch):
    print('Paired candidates',vs,flush=True)
    try:stats=cross.measure(streams,banks,vs,call,verify,output,13)
    finally:B.run=orig
    scoring={}
    for v in vs[1:]:
        data=[r for r in stats if r['variant']==v.name]
        assert len(data)==18
        hold=[r for r in data if r['k'] not in STAGE]
        assert len(hold)==12
        scoring[v.name]=dict(median=st.median(r['saved_us'] for r in data),floor=min(r['saved_us'] for r in data),
            positive=sum(r['saved_us']>0 for r in data),wins=sum(r['wins'] for r in data),rounds=sum(r['rounds'] for r in data),
            holdout_median=st.median(r['saved_us'] for r in hold),holdout_wins=sum(r['wins'] for r in hold),
            holdout_positive=sum(r['saved_us']>0 for r in hold),config=vars(v))
    ok=[v for v,a in scoring.items() if a['median']>=8 and a['floor']>=-5 and a['wins']>=156
        and a['positive']>=15 and a['holdout_positive']>=10 and a['holdout_median']>=8 and a['holdout_wins']>=104]
    chosen=max(ok,key=lambda key:scoring[key]['holdout_median'],default='unchanged')
    (output/'choice.json').write_text(json.dumps(dict(baseline=vars(vs[0]),scores=scoring,selected=chosen),indent=2))
    print('Selected',chosen,flush=True)
    return chosen
