"""Conservative coverage certificate. Uses next snapshot only for post-hoc diagnostics.
The selector itself never consults these labels, checkpoints or previous requests."""
from coverage21 import *
def classify(d,rank,targets):
    raw=order[rank]-rank*RANK
    init,slots=prepare21(raw,rank,d.prompt)
    path,=TRACE.glob(d.name+'-*')
    maps=np.memmap(path/f'map{rank}.i32',dtype='i4',mode='r').reshape(-1,N)
    assert np.array_equal(maps[0],init)
    lock=np.ones(N,dtype=bool);lock[slots]=False
    assert np.all(maps[:,lock]==init[lock])
    for m in maps:assert len(np.unique(m))==N
    absent=np.zeros_like(targets,dtype=bool)
    guaranteed=np.zeros_like(targets,dtype=bool)
    prev_abs=np.zeros_like(targets,dtype=bool)
    changed=0;displaced=0;possible=0
    legal=np.zeros(RANK,dtype=bool);legal[raw]=True
    for b,start in enumerate(range(0,d.n,32)):
        end=min(start+32,d.n)
        old=maps[b]
        pre=np.zeros(RANK,dtype=bool);pre[old]=True
        stable=np.zeros_like(pre);stable[old[lock]]=True
        # Unobserved candidates may enter one of 32 temporary slots each window.
        # At most 32 attempts and 256 protected promotions occur per 32 calls.
        # An alternative newly added and then confirmed in this interval must
        # leave the former protected row somewhere in the final snapshot.
        maybe=np.ones_like(pre)
        if b+1<len(maps):
            new=maps[b+1]
            post=np.zeros_like(pre);post[new]=True
            changed_slots=slots[:480][old[slots[:480]]!=new[slots[:480]]]
            assert len(changed_slots)<=256
            stream=d.raw[start:end,2160:2168][np.arange(8)[None,:]<d.count[start:end,None]]
            assert np.isin(new[changed_slots]+rank*RANK,stream).all()
            stable[old[slots[:480][old[slots[:480]]==new[slots[:480]]]]]=True
            maybe=post.copy()
            newly=new[changed_slots]
            confirmed=~post[old[changed_slots]]
            maybe[newly[confirmed]]=False
            changed+=len(changed_slots);displaced+=int(confirmed.sum())
            possible+=int((~confirmed).sum())
        for i in range(start,end):
            q=targets[i]-rank*RANK
            ok=(q>=0)&(q<RANK)
            y=q[ok]
            absent[i,ok]=(~pre[y]&~maybe[y]) if i>start else ~pre[y]
            guaranteed[i,ok]=stable[y] if i>start else pre[y]
            prev_abs[i,ok]=~pre[y]
            out=d.raw[i,2160:2160+d.count[i]]-rank*RANK
            out=out[(out>=0)&(out<RANK)]
            maybe[out]=True
    assert not (absent&guaranteed).any()
    assert not (absent[:,7:]).any(),'certificate contradicts observed top16'
    return absent[:,:7],guaranteed[:,:7],prev_abs[:,:7],(changed,displaced,possible)
def collect(d):
    target=np.concatenate([d.gz,d.raw[:,:112]],axis=1)
    absent=np.zeros_like(d.gz,dtype=bool);known=absent.copy();prev=known.copy()
    for rank in [0,1]:
        a,k,p,stats=classify(d,rank,target)
        print(d.name,rank,'protected changes, old gone, old survived',*stats)
        absent|=a;known|=k;prev|=p
    rows=[]
    for arm in (38,44,52,71):
        a,x=linked(d,parameters(arm),diag=True)
        z=x[:,:,0]>=0;miss=(x[:,:,1]<0)&z;stop=(x[:,:,2]<0)&z
        for mode in (1,2,3):
            use,fixed,n,effective=simulate(d,1,mode,d.gz)
            for tag in (('train','inner') if d.name in ('seo','scene') else ('valid',)):
                idx=getattr(d,tag)
                m=idx[:,None]&miss
                g=m&fixed
                rows.append(dict(name=d.name,split=tag,policy=arm,mode=mode,effective=effective,n=int(idx.sum()),
                                 outside16=int(m.sum()),absent_floor=int((m&absent).sum()),
                                 absent_ceiling=int((m&~known).sum()),available_floor=int((m&known).sum()),
                                 new_floor=int((g&absent).sum()),new_ceiling=int((g&~known).sum()),
                                 prior_proxy=int((g&prev).sum())))
    return rows
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):rows+=collect(task(name))
    save('final/bounds.csv',rows)
    fields=['outside16','absent_floor','absent_ceiling','available_floor','new_floor','new_ceiling','prior_proxy']
    print(fields)
    for arm in (38,44,52,71):
        for tag in ('train','inner','valid'):
            group=[r for r in rows if r['policy']==arm and r['split']==tag and r['mode']==1]
            print(arm,tag,*[sum(r[k] for r in group) for k in fields])
