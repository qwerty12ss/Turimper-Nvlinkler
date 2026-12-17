from vocab import *
from lexicon21 import select21,prepare21,profile21,RANK,N,FIX
FLAGS=np.fromfile(HOME/'lexicon21.u8',np.uint8)
from screen import TRACE
def simulate(d,rank,mode,eval_tokens):
    # Simulate confirmed replacement exactly on a no-speculation projection.
    # Previous target tile winners are not in the archived trace and cannot be inferred.
    old=order[rank]-rank*RANK
    schedule,effective=select21(rank,old,FLAGS,mode,d.prompt)
    arr,slots=prepare21(schedule,rank,d.prompt)
    legal=np.zeros(RANK,dtype=bool);legal[old]=True
    active=np.zeros(RANK,dtype=bool);active[arr]=True
    lock=np.zeros(RANK,dtype=bool);lock[arr]=True;lock[arr[slots]]=False
    idx=np.zeros(RANK,dtype=bool)
    n=0
    known0=np.zeros_like(eval_tokens,dtype=bool)
    known=np.zeros_like(eval_tokens,dtype=bool)
    fixed=np.zeros_like(eval_tokens,dtype=bool)
    events=np.zeros(d.n,np.int32)
    y=eval_tokens-rank*RANK
    for i in range(d.n):
        ii=(y[i]>=0)&(y[i]<RANK)
        known[i,ii]=active[y[i,ii]]
        fixed[i,ii]=lock[y[i,ii]]
        w=d.raw[i,2160:2160+d.count[i]]-rank*RANK
        for t in w[(w>=0)&(w<RANK)]:
            if active[t] or not legal[t]:continue
            k=slots[n%(512-32)]
            active[arr[k]]=False;active[t]=True;arr[k]=t;n+=1
            if n==480:events[i]=1
    return known,fixed,n,effective
def observed(d,eval_tokens):
    path,=TRACE.glob(d.name+'-*')
    y=eval_tokens
    before=np.zeros_like(eval_tokens,dtype=bool);after=before.copy()
    diffs=[]
    for rank in [0,1]:
        raw=order[rank]-rank*RANK
        init,slots=prepare21(raw,rank,d.prompt)
        maps=np.memmap(path/f'map{rank}.i32',dtype='i4',mode='r').reshape(-1,N)
        assert np.array_equal(maps[0],init)
        lock=np.ones(N,dtype=bool);lock[slots]=False
        assert np.all(maps[:,lock]==init[lock])
        active=np.zeros((len(maps),RANK),dtype=bool)
        active[np.arange(len(maps))[:,None],maps]=True
        t,k=np.nonzero((y>=rank*RANK)&(y<(rank+1)*RANK))
        tt=y[t,k]-rank*RANK
        a=t//32;b=np.minimum((t+31)//32,len(maps)-1)
        before[t,k]=active[a,tt];after[t,k]=active[b,tt]
    return before,after
def compute(name):
    d=task(name)
    y=d.gz
    valid=y>=0
    before,after=observed(d,y)
    init=simulate(d,0,0,y)[0]
    old=simulate(d,1,0,y)[0]
    assert not (init&old).any()
    old|=init
    results=[]
    for kind in (0,1,2,3,4,5):
        live,fixed,inserts,effective=simulate(d,1,kind,y)
        live|=init
        for arm in (38,40,52,71):
            a,x=linked(d,parameters(arm),diag=True)
            z=x[:,:,0]>=0;miss=(x[:,:,1]<0)&z;stop=(x[:,:,2]<0)&z
            accepted=z&~stop
            for tag in (('train','inner') if name in ('seo','scene') else ('valid',)):
                m=getattr(d,tag)[:,None]&valid
                def n(g):return int((m&g).sum())
                # A word missing at the checkpoint immediately AFTER its
                # prediction may already have become available by confirmation.
                results.append(dict(name=name,split=tag,policy=arm,kind=kind,effective=effective,n=int(getattr(d,tag).sum()),positions=n(z),accepted=n(accepted),raw_misses=n(miss),baseline_absent=n(miss&~old),baseline_absent_previous=n(miss&~before),baseline_absent_both=n(miss&~before&~after),fixed_gain=n(miss&~old&fixed),fixed_gain_previous=n(miss&~before&fixed),fixed_gain_both=n(miss&~before&~after&fixed),newly_eligible=n(miss&~old&live),lost_accepted=n(accepted&old&~live),lost_stops=n(stop&old&~live),lost_nonascii=n(accepted&old&~live&(FLAGS[np.maximum(0,y)]==1)),remaining_absent=n(miss&~live),confirmed_rank1=inserts,still_active=n(miss&old),checkpoint_before_disagree=n(miss&(old!=before))))
    return results
if __name__=='__main__':
    locked={'1':18006,'2':12288,'3':'last512:c>=6 and 2*c>=l full, c>=4 and 6*c>=l partial, default original'}
    f=HOME/'frozen.json';s=json.dumps(locked,indent=2)
    if not f.exists():f.write_text(s)
    assert f.read_text()==s
    rows=[]
    for k in ('seo','scene','guide','jsonedit'):
        rows+=compute(k)
    save('final/coverage.csv',rows)
    fields=['raw_misses','baseline_absent','baseline_absent_previous','fixed_gain','fixed_gain_previous','lost_accepted','lost_stops','remaining_absent']
    print(fields)
    for arm in (38,71):
        for tag in ('train','inner','valid'):
            for mode in (1,2,3,4,5):
                group=[r for r in rows if r['policy']==arm and r['split']==tag and r['kind']==mode]
                print(arm,tag,mode,*[sum(r[k] for r in group) for k in fields])
    for r in rows:
        if r['policy']==71 and r['kind']==3:print('auto',r['name'],r['split'],r['effective'],r['fixed_gain'],r['lost_accepted'],r['confirmed_rank1'])
