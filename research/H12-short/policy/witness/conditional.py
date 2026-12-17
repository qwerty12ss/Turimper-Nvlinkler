from pathlib import Path
import numpy as np,sys,collections as cc
HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE.parent))
from screen import Task,save
from freeze import vector,labels
def measurements(d):
    r=d.raw
    tree=r[:,2016:2144].reshape(-1,8,16)
    candidates=r[:,:112].reshape(-1,7,16)
    target=r[:,2144:2152]
    output=r[:,2160:2168]
    predicted=d.predict(vector(*labels['W7EI']))[0]
    rows=[]
    for i in np.flatnonzero(d.train)[1:]:
        prev=i-1;n=int(d.count[prev])
        t=tree[prev];y=target[prev];h=output[prev]
        path=[0]
        for j in range(1,n):
            ix=np.flatnonzero((t[:,8]==path[-1])&(t[:,10]==h[j-1]))
            assert len(ix)==1
            path.append(int(ix[0]))
        assert (y[path]==h[:n]).all()
        for level in range(7):
            children=np.flatnonzero(t[:,9]==n+level)
            if not len(children):break
            for filt in (2,3,4,5):
                if not level:continue
                ids=children
                if filt in (2,3):ids=ids[t[children,10]==d.gz[i,level-1]]
                if filt in (3,5):ids=ids[(t[t[ids,n+1:n+level+1],10]==d.gz[i,:level]).all(axis=1)]
                if filt==4:ids=ids[(t[t[ids,8],10]==d.gz[i,level-1])]
                if not len(ids):continue
                names=cc.Counter(y[ids])
                tok,c=names.most_common(1)[0]
                gold=int(d.gz[i,level]); z=candidates[i,level]
                rows.append(dict(filt=filt,depth=level,n=n,width=len(ids),votes=c,unique=sum(x==c for x in names.values())==1,
                     hit=int(tok==gold),anyhit=int(gold in names),top=int(z[0]==gold),topagree=int(z[0]==tok),
                     in16=int(tok in z),miss=int(gold not in z),reached=int(level<=predicted[i]),blocked=int(level==predicted[i])))
    return rows
def stats():
    table=[]
    for name in ('seo','scene'):
        rows=measurements(Task(name))
        for filt in (2,3,4,5):
            for d in (0,1,2,-1):
                for size in ('all','maj','strong','max','one','other'):
                    def usable(z):
                        if z['filt']!=filt or (d>=0 and z['depth']!=d):return False
                        if size=='maj':return z['votes']>=2 and z['votes']*2>z['width']
                        if size=='strong':return z['votes']>=3 and z['votes']*2>z['width']
                        if size=='max':return z['votes']>=2 and z['votes']==z['width']
                        if size=='one':return z['width']==1
                        if size=='other':return not z['topagree']
                        return True
                    rr=list(filter(usable,rows))
                    if not rr:continue
                    a=len(rr);b=sum(z['blocked'] for z in rr)
                    s=dict(task=name,filt=filt,depth=d,size=size,total=a,hit=sum(z['hit'] for z in rr),anyhit=sum(z['anyhit'] for z in rr),top=sum(z['top'] for z in rr),disagree=sum(1-z['topagree'] for z in rr),blocked=b,
                     potential=sum(z['blocked']*z['hit'] for z in rr),anypotential=sum(z['blocked']*z['anyhit'] for z in rr),outside=sum(z['blocked']*z['miss']*z['hit'] for z in rr))
                    table.append(s)
                    if d in [0,-1] and size in ('all','maj'):print(*s.values())
    save('witness/recovery-chain.csv',table)
if __name__=='__main__':stats()
