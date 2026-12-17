from pathlib import Path
import sys
HOME=Path(__file__).parent.resolve()
sys.path.insert(0,str(HOME.parent/'witness/span'))
from selftest import bases20,param,choices
from span_cpu import *
def parameters(arm):
    if arm in (36,38):
        v=policy(30);v[56:62]=[2,int(arm<38),6,6,3,0]
    elif arm==44:
        v=policy(40);v[67]=31
    else:v=param(arm)
    return v
def analyse(d,base):
    a,z=linked(d,parameters(base),diag=True)
    mask=d.train[:,None]&(z[:,:,0]>=0)&(np.arange(d.n)>0)[:,None]
    t,dep=np.nonzero(mask)
    left=np.where(dep>0,d.gz[t,dep-1],d.raw[t,2152])
    gold=d.gz[t,dep]
    end=z[mask][:,2]<0
    missed=z[mask][:,1]<0
    raw=d.raw[:,:112].reshape(-1,7,16)
    scores=d.raw[:,112:1904].reshape(-1,7,16,16).view(np.float32)
    uni=d.raw[:,1904:2016].reshape(-1,7,16).view(np.float32)
    curr=raw[t,dep]
    existing=z[mask][:,18]
    n=d.count[t-1]
    src=[]
    def line(key,ids,permit):
        support=np.any((ids==gold[:,None])&permit,axis=1)
        cov=permit.any(-1);best=np.where(permit,1,0).argmax(-1)
        top=ids[np.arange(len(t)),best]
        rows.append(dict(name=d.name,arm=base,mechanism=key,n=len(t),stop=int(end.sum()),miss=int(missed.sum()),calls=int(cov.sum()),top1=int((cov&(top==gold)).sum()),opportunity=int((support&end).sum()),outside=int((support&missed).sum()),rec1=int((cov&(top==gold)&end).sum()),out1=int((cov&(top==gold)&missed).sum()),free=int((support&missed&(existing<0)).sum())))
    rows=[]
    for mode in ('past','current'):
        at=t-1 if mode=='past' else t
        for offset in (-2,-1,0,1,2):
            d2=dep+offset+(n if mode=='past' else 0)
            valid=(d2>=0)&(d2<7)
            k2=np.clip(d2,0,6)
            new=raw[at,k2]
            prev=raw[at,np.clip(k2-1,0,6)]
            found=(prev==left[:,None])&(d2>0)[:,None]
            index=found.argmax(axis=1)
            use=found.any(-1)
            predicted=np.where(use[:,None],scores[at,k2,index],uni[at,k2])
            ordered=np.take_along_axis(new,(-predicted).argsort(-1),axis=1)
            for tag,x,ok in (('raw',new,valid),('pred',ordered,valid),('conditional',ordered,valid&use)):
                line(f'{mode}_{offset}_{tag}',x,np.broadcast_to(ok[:,None],x.shape))
    prev=d.raw[t-1,2016:2144].reshape(-1,8,16)
    tt=d.raw[t-1,2144:2152]
    node=prev[:,:,10]
    v=prev[:,:,9]-n[:,None]
    eq=v==dep[:,None]
    reach=v>=0
    same=node==left[:,None]
    for label,valid in [('any',reach),('position',eq),('other',reach&~same),('other_eq',eq&~same)]:
        line('target_'+label,tt,valid)
        line('node_'+label,node,valid)
        votes=((tt[:,:,None]==tt[:,None,:])&valid[:,None,:]).sum(-1)
        for k in (2,3):line('votes_'+label+str(k),tt,(votes>=k)&valid)
    return rows
if __name__=='__main__':
    rows=[]
    train=[task(n) for n in ('seo','scene')]
    for arm in (38,40,52,71):
        for d in train:rows.extend(analyse(d,arm))
    save('final/opportunity.csv',rows)
    for arm in (38,71):
        print('arm',arm)
        for key in dict.fromkeys(r['mechanism'] for r in rows):
            if ('raw' in key or 'votes' in key or 'node' in key) and 'other' not in key:continue
            g=[r for r in rows if r['arm']==arm and r['mechanism']==key]
            print(key,*[sum(r[k] for r in g) for k in ['calls','top1','opportunity','outside','rec1','out1','free']])
