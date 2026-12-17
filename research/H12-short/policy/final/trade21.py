from coverage21 import *
def baseline():
    rows=[]
    for rank in [0,1]:
        raw=order[rank]-rank*RANK
        prev=raw[:N]
        for mode in (0,1,2):
            new,eff=select21(rank,raw,FLAGS,mode,[])
            changed=~np.isin(prev,new[:N])
            classes=FLAGS[prev+rank*RANK]
            rows.append(dict(rank=rank,mode=mode,retained=int((~changed).sum()),lost=int(changed.sum()),
                 russian=int((FLAGS[new[:N]+rank*RANK]==1).sum()),lost_cyr=int((changed&(classes==1)).sum()),
                 lost_latin=int((changed&(classes==2)).sum()),lost_cjk=int((changed&(classes==3)).sum()),
                 lost_rest=int((changed&~np.isin(classes,[1,2,3])).sum()),
                 lost_first_4096=int(changed[:4096].sum()),lost_first_8192=int(changed[:8192].sum()),
                 lost_first_16384=int(changed[:16384].sum())))
    save('final/schedules.csv',rows)
    for r in rows:print(*r.values())
def measure():
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=task(name)
        ids=d.raw[:,:112].copy()
        for kind in (1,2,3):
            use,fixed,n,effective=simulate(d,1,kind,ids)
            p=use.reshape(d.n,7,16)|(ids.reshape(d.n,7,16)<RANK)
            actual,mapped=observed(d,ids)
            assert np.all(actual[::32])
            teacher_hits=ids.reshape(d.n,7,16)==d.gz[:,:,None]
            for arm in (38,71):
                a,x=linked(d,parameters(arm),diag=True)
                z=x[:,:,0]>=0;miss=(x[:,:,1]<0)&z;stop=(x[:,:,2]<0)&z;accepted=z&~stop
                for tag in (('train','inner') if name in ('seo','scene') else ('valid',)):
                    idx=getattr(d,tag)
                    m=idx[:,None]&z
                    lost=(~p)&m[:,:,None]
                    rows.append(dict(arm=arm,name=name,split=tag,mode=kind,effective=effective,n=int(idx.sum()),
                     seen=int(m.sum()),removed=int(lost.sum()),removed_top1=int(lost[:,:,0].sum()),removed_at_root=int(lost[:,0,0].sum()),
                     gold=int((lost&teacher_hits).sum()),previous_inactive=int((m[:,:,None]&~actual.reshape(d.n,7,16)).sum()),
                     removed_accepted=int((lost&teacher_hits&accepted[:,:,None]).sum()),rows_with_loss=int(lost.any(-1).sum())))
    save('final/trade.csv',rows)
    for x in rows:
        if x['arm']==71 and x['mode']==1:print(*x.values())
if __name__=='__main__':baseline();measure()
