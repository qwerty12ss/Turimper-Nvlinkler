"""Short gated comparison on the current H12 R5 expert stage, independent LRU state per layer.
IDs and mask match the archives. Per-rank weights and activations rotate through three real snapshots.
The projection inputs are not the complete model. All elapsed times are for a 38-layer replay.
"""
from campaign4 import *
from gen_words import variants
from keep_runtime import Keep
import cache_cpu as L
import word_base as W
from word_cases import windows
from word_bits import reference,candidate
ACTIVE=range(1,39)
CHUNKS=((6,1048576),(8,524288),(7,16384),(9,8192))
SIZE=672 # words in the per-layer token metadata area
OFF=(0,64,128,192,256,320,576,582,588)
PROB,IDS,SRC,LOGICAL,ORIGINAL,TASKS,COUNT,STATS,MAPPED=OFF

def packed(mm):
    return mm==110001 or 330000<=mm<340000 or 550000<=mm<590000

def unpack(tensor,v):
    if not packed(v.merged) and v.merged!=110002:return tensor
    pack=2 if v.merged==110002 else 1
    return tensor.view(-1,64,16//pack,4,pack,2,2).permute(0,1,2,4,5,3,6).contiguous().view_as(tensor)

def classify(key):
    if key in (100,41610):return 'original'
    if 110000<=key<120000:return 'pairmix'
    if 220000<=key<250000:return 'stride13'
    if 310000<=key<350000:return 'words'
    if 500000<=key<590000:return 'stripes'
    raise ValueError('unknown dispatch '+str(key))

def setup(out):
    global dispatch13,dispatch2,api,selection,keep,baseline
    settings=W.config()
    keep=settings['keep']
    baseline=Step(merged=settings['merged'],grouped=settings['grouped'])
    (out/'r5.json').write_text(json.dumps(settings,indent=2))
    C.init_campaign(out,True)
    lib=ct.CDLL(str(BASE/('words_p.so' if packed(baseline.merged) else 'words.so')))
    audit=op(lib,'audit_words',[P,P])
    expected=reference()
    assert np.array_equal(expected,candidate())
    trials=[]
    for r,s in enumerate(C.streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            x=B.new_raw(expected.shape)
            check(audit(x.data_ptr(),s.cuda_stream))
            assert np.array_equal(x.cpu().numpy().view('u4'),expected)
            trials.append(dict(gpu=r+3,pairs=65536,fields=8,bitdiff=0))
    csvfile(out/'bits.csv',trials)
    print('PRMT audit 65536 x 8 bitdiff 0, R5',settings,flush=True)
    pair=ct.CDLL(str(BASE/'pairmix.so'))
    stride=ct.CDLL(str(BASE/'stride13.so'))
    dispatch13={'original':C.united,'words':choice13(lib,'word13_call'),
                'pairmix':choice13(pair,'paired13'),'stride13':choice13(stride,'stride13_call')}
    dispatch2={'original':C.combined,'words':choice13(lib,'word2_call'),'pairmix':choice13(pair,'paired2')}
    C.united=lambda *args:dispatch13[classify(args[-2])](*args)
    C.combined=lambda *args:dispatch2[classify(args[-2])](*args)
    selection=op(ct.CDLL(str(BASE/'opt.so')),'select12_call',[P]*4+[I]+[P]*7+[I,I,P])
    runtime=ct.CDLL(str(Path((REF/'runtime').read_text().strip())/'libstage.so'))
    api=Keep(BASE/'keep8.so',runtime)

def static_case(d,y,stt,v,part,trace=False):
    C.launch(d,y,stt,v,part,trace)
    if trace and (packed(v.merged) or v.merged==110002):y['act'].copy_(unpack(y['act'],v))

def variants1():
    # Paired layouts can be used only as a unit, never with a vanilla activation buffer.
    mm=baseline.merged;g=baseline.grouped
    if mm==110002:mm,g=100,41610
    vs=[baseline]
    for side in (13,2):
        for key,c,d in variants(side):
            if packed(mm):key+=20000
            v=Step(f'w{side}_{c:02d}_u{d}',merged=key if side==13 else mm,grouped=key if side==2 else g)
            vs.append(v)
    return vs

def logits(seq):
    x=np.full((40,8,256),-16,dtype='f2')
    np.put_along_axis(x,seq,np.arange(8,0,-1,dtype='f2'),axis=-1)
    return x

class Rank:
    def __init__(self,r,s):
        self.r=r;self.s=s
        self.meta=B.new_raw((40,2048))
        self.fmt=torch.from_numpy(L.FMTS).cuda()
        self.gpu=[];self.host=[]
        for data,off,_ in C.banks[r]:
            assert off==0
            src=[data[i].reshape(256,n) for i,n in CHUNKS]
            self.gpu.append(src)
            self.host.append([t.cpu().pin_memory() for t in src])
        count=int(L.SLOTS[1:39].sum())
        size=count*sum(n for _,n in CHUNKS)
        free,_=torch.cuda.mem_get_info()
        assert free>size+1536*1024**2,('insufficient free VRAM for isolated LRU replay',r,free,size)
        self.store=[torch.empty((count,n),device='cuda',dtype=torch.uint8) for _,n in CHUNKS]
        initial=0
        self.inputs={};self.physical={}
        self.last=None
        for l in ACTIVE:
            n=int(L.SLOTS[l]);a=(l-1)%3
            data=C.banks[r][a][0][:]
            sl=self.physical[l]=[t[initial:initial+n] for t in self.store]
            for (idx,_),value in zip(CHUNKS,sl):data[idx]=value
            api.bind(r*40+l,self.meta[l],n,self.host[a],sl)
            self.inputs[l]=[t.data_ptr() for t in data]
            initial+=n
        assert initial==count
        print('independent FP8 slots',r+3,count,size,'bytes',flush=True)
    def restore(self,start,after):
        # A graph visits every layer once. Every evicted row is dead until overwritten.
        # Between cases only changed rows need a restore to the known initial state.
        for l in ACTIVE:
            n=int(L.SLOTS[l])
            ids=start[l,256:256+n]
            assert ids.min()>=0 and ids.max()<256 and len(np.unique(ids))==n
            prev=self.last
            if prev is None:
                take=torch.from_numpy(ids.astype('i8')).cuda()
                for d,s in zip(self.physical[l],self.gpu[(l-1)%3]):
                    torch.index_select(s,0,take,out=d)
            else:
                changed=np.flatnonzero(ids!=prev[l,256:256+n])
                if len(changed):
                    put=torch.from_numpy(changed.astype('i8')).cuda()
                    take=torch.from_numpy(ids[changed].astype('i8')).cuda()
                    for d,s in zip(self.physical[l],self.gpu[(l-1)%3]):
                        d.index_copy_(0,put,s.index_select(0,take))
        self.last=after

def outputs():
    return dict(rows=B.new_raw((38,SIZE)),sum=f16((38,8,2048)),act=f16((38,64,256)),
                 w13=f16((38,64,512)),w2=f16((38,64,2048)))

def addresses(rank,x,y,trace):
    out=[]
    for i,l in enumerate(ACTIVE):
        p=rank.inputs[l]
        b=y['rows'].data_ptr()+i*SIZE*4
        pp,ii,src,logical,orig,task,n,stats,mapped=(b+4*a for a in OFF)
        select=(x.data_ptr()+l*4096,pp,ii,src,1,None,rank.fmt.data_ptr()+l*1024,logical,
                orig if trace else None,task,n,stats,int(L.DEFAULT[l]))
        plan=(task,n,mapped,0)
        a=y['act'][i].data_ptr();z=y['sum'][i].data_ptr()
        up=(*plan,p[4],p[6],p[7],p[10],p[11],p[12],a,y['w13'][i].data_ptr() if trace else None,None)
        down=(*plan,a,p[8],p[9],p[13],p[14],p[15],pp,z,y['w2'][i].data_ptr() if trace else None)
        out.append((select,rank.r*40+l,logical,mapped,up,down))
    return out

def replay(x,y,stt,v,part,trace=False):
    meta,start=x
    meta.copy_(start)
    fn13=dispatch13[classify(v.merged)]
    fn2=dispatch2[classify(v.grouped)]
    for args,table,logical,mapped,up,down in y['trace' if trace else 'plain']:
        if keep:
            check(api.call(*args,table,mapped,keep,stt))
            if keep<=2:check(api.fill(table,stt))
        else:
            check(selection(*args,838,stt));check(api.ref(table,logical,mapped,stt))
        check(fn13(*up,v.merged,stt))
        check(fn2(*down,v.grouped,stt))

def exact(x,y,label):
    if torch.equal(x,y):return
    ix=tuple((x!=y).nonzero()[0].tolist())
    raise RuntimeError(('bitdiff',label,ix,x[ix].item(),y[ix].item()))
def single(rank,case,vs,checks):
    row,seq,start,after,mapping=case
    rank.restore(start,after)
    x=torch.from_numpy(logits(seq)).cuda()
    snapshot=torch.from_numpy(start).cuda()
    expected=torch.from_numpy(after).cuda()
    ref=outputs();alt=outputs()
    for y in (ref,alt):
        y['trace']=addresses(rank,x,y,True)
        y['plain']=addresses(rank,x,y,False)
        y['x']=x  # graph references this storage for its entire lifetime
    for v in vs:
        y=ref if v==baseline else alt
        y['rows'].zero_()
        for name in ('act','sum','w13','w2'):y[name].fill_(float('nan'))
        replay((rank.meta,snapshot),y,rank.s.cuda_stream,v,'full',True)
        exact(rank.meta,expected,(row['k'],v.name,'metadata'))
        if v==baseline:
            exact(y['rows'][:,IDS:IDS+64],torch.from_numpy(seq[1:39]).cuda().reshape(38,64),'expert IDs')
            exact(y['rows'][:,MAPPED:MAPPED+64],torch.from_numpy(mapping[1:39]).cuda(),'physical rows')
            for n in ('act','sum','w13','w2'):
                assert y[n].isfinite().all(),(row['k'],rank.r,n)
        else:
            exact(y['rows'],ref['rows'],(row['k'],v.name,'top8/plan'))
            for n in ('w13','w2','sum'):
                exact(y[n].view(torch.int16),ref[n].view(torch.int16),(row['k'],v.name,n))
            exact(unpack(y['act'],v).view(torch.int16),unpack(ref['act'],baseline).view(torch.int16),
                  (row['k'],v.name,'activation'))
        checks.append(dict(**row,gpu=rank.r+3,layers=38,variant=v.name,bitdiff=0))
    return (rank.meta,snapshot),ref,alt

def trial(ranks,case,vs,checks,rounds,stage):
    c=B.Pair.__new__(B.Pair);c.streams=C.streams;c.data={};c.out={};c.k=case[0]['k']
    for rank in ranks:
        with torch.cuda.device(rank.r),torch.cuda.stream(rank.s):
            x,y,z=single(rank,case,vs,checks)
            c.data[rank.r]=x
            for v in vs:c.out[rank.r,v.name]=y if v==baseline else z
    B.run=replay
    try:return c.test(vs,'full',rounds,1,1,433919,stage)
    finally:B.run=C.orig

def execute(ranks,cases,vs,out,stage,rounds,start):
    logs=[];checks=[]
    prefix='screen-' if stage=='screen' else ''
    for case in cases:
        row=case[0]
        logs+=trial(ranks,case,vs,checks,rounds,stage)
        csvfile(out/(prefix+'checks.csv'),checks);csvfile(out/(prefix+'raw.csv'),logs)
        print(stage,row['k'],'window',row['window'],'unique',row['unique'],'misses',row['misses'],
              'bitdiff 0 elapsed',round(time.monotonic()-start,2),flush=True)
    stats=summary(logs);csvfile(out/(prefix+'summary.csv'),stats)
    return stats

def rank_name(stats,v):
    rows=[r['saved_us'] for r in stats if r['variant']==v.name]
    return st.median(rows)+min(rows)*.25
def finalists(stats,vs):
    up=sorted([v for v in vs if classify(v.merged)=='words'],key=lambda x:rank_name(stats,x),reverse=True)
    down=sorted([v for v in vs if classify(v.grouped)=='words'],key=lambda x:rank_name(stats,x),reverse=True)
    duo=Step('best_both',merged=up[0].merged,grouped=down[0].grouped)
    return [baseline,up[0],down[0],duo]
def aggregate(stats,v):
    rows=[r for r in stats if r['variant']==v.name]
    assert len(rows)==24
    def detail(f):
        part=[r for r in rows if f(r)]
        ds=[r['saved_us'] for r in part]
        return dict(median=st.median(ds),floor=min(ds),positive=sum(x>0 for x in ds),pairs=len(ds),
                   wins=sum(r['wins'] for r in part),rounds=sum(r['rounds'] for r in part))
    return dict(config=vars(v),overall=detail(lambda r:True),holdout=detail(lambda r:r['k']%100>0),
                 hit=detail(lambda r:r['k']%100<=1),miss=detail(lambda r:r['k']%100>=2))
def eligible(a):
    s=a['overall'];h=a['holdout']
    return s['median']>=8 and s['floor']>=-5 and s['positive']>=21 and s['wins']>=s['rounds']*2/3 and (
       h['median']>=8 and h['positive']>=16 and h['wins']>=h['rounds']*2/3
       and all(a[k]['median']>=6 for k in ('hit','miss')))
def main(out):
    start=time.monotonic()
    setup(out)
    vs=variants1()
    assert len(vs)==51
    cases=list(windows())
    assert len(cases)==12
    csvfile(out/'cases.csv',[x[0] for x in cases])
    C.edges(vs,out,static_case)
    ranks=[]
    for r,s in enumerate(C.streams):
        with torch.cuda.device(r),torch.cuda.stream(s):ranks.append(Rank(r,s))
    screen=execute(ranks,[x for x in cases if x[0]['phase']=='screen'],vs,out,'screen',9,start)
    final=finalists(screen,vs)
    print('finalists',final,flush=True)
    extra=out/'combined';extra.mkdir()
    C.edges([baseline,final[-1]],extra,static_case)
    paired=execute(ranks,cases,final,out,'verify',13,start)
    scores={v.name:aggregate(paired,v) for v in final[1:]}
    for name,q in scores.items():
        print(name,'median, min',round(q['overall']['median'],3),round(q['overall']['floor'],3),
              'hold med',round(q['holdout']['median'],3),'wins',q['holdout']['wins'],'/',q['holdout']['rounds'],
              'hit/miss',round(q['hit']['median'],3),round(q['miss']['median'],3),flush=True)
    winners=[name for name,q in scores.items() if eligible(q)]
    pick=max(winners,key=lambda n:scores[n]['holdout']['median'],default='unchanged')
    result=dict(selected=pick,r5=W.config(),control=vars(baseline),scores=scores,elapsed_sec=time.monotonic()-start)
    (out/'choice.json').write_text(json.dumps(result,indent=2)+'\n')
    print('selected',pick,'elapsed',round(result['elapsed_sec'],2),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
