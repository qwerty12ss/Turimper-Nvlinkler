from prompt import *
from collections import defaultdict, Counter
def assay(d):
    _,z=predict(d,policy(40),diag=True)
    words=np.r_[d.raw[0,2152],d.raw[:,2160:2168][np.arange(8)[None,:]<d.count[:,None]]]
    begin=np.r_[1,1+np.cumsum(d.count)[:-1]]
    raw=d.raw[:,:112].reshape(-1,7,16)
    q=d.raw[:,112:1904].view(np.float32).reshape(-1,7,16,16)
    un=d.raw[:,1904:2016].view(np.float32).reshape(-1,7,16)
    x=.8*q+.2*un[:,:,None,:]
    prior={};last=2
    table=defaultdict(list)
    pref=input_tokens(d.name)[-512:]
    for p,t,f in zip(pref,pref[1:],pref[2:]):table[p,f].append(t)
    input_lookup={k:c[-1] for k,c in table.items() if len(set(c))==1}
    counts=defaultdict(Counter)
    labels=defaultdict(dict)
    for i in np.flatnonzero(d.train):
        for j in range(last,begin[i]):prior[words[j-2],words[j]]=words[j-1]
        last=begin[i]
        for k in range(6):
            row=z[i,k]
            if row[0]<0:continue
            tok=words[begin[i]+k-1]
            gold=d.gz[i,k]
            stop=row[2]<0
            miss=row[1]<0
            pred=row[18]
            first=raw[i,k,0]
            col=int(row[22])
            cond=x[i,k,col].argmax()
            after=raw[i,k+1,0]
            top=raw[i,k,cond]
            second=raw[i,k,np.argsort(-x[i,k,col])[1]]
            top2=raw[i,k+1,x[i,k+1,cond].argmax()]
            guess_all={}
            for suffix in (0,1,2,4,8):
                if suffix==0:future=[top2]
                else:future=raw[i,k+1,:suffix]
                for label,bucket in [('h',prior),('q',input_lookup)]:
                    guesses=[bucket.get((tok,f),-1) for f in future]
                    guesses=[v for v in guesses if v>=0]
                    if guesses:guess_all[label+str(suffix)]=guesses
            keys={'token0':(tok,first),'tokenc':(tok,top),'cond':(top,second),'next':(top,top2),'unary':(first,after),'nextcond':(tok,top2),'nextu':(tok,after),'pair':(first,raw[i,k,1])}
            for label,key in keys.items():
                if key in labels[label]:guess_all[label]=[labels[label][key]]
            for label,g in guess_all.items():
                c=counts[label];c['n']+=1
                c['hit']+=g[0]==gold;c['any']+=gold in g
                c['end']+=stop;c['recover']+=stop and gold==g[0]
                c['outside']+=miss and gold==g[0]
                c['extra']+=stop and gold in g
                c['new']+=pred<0;c['new_hit']+=pred<0 and g[0]==gold;c['new_recovery']+=pred<0 and stop and gold==g[0]
        # All supervised labels are from the window just completed.
        tree=d.raw[i,2016:2144].reshape(8,16)
        for node in range(8):
            k=tree[node,9]
            if k>=6:continue
            tok=d.raw[i,2152] if not node else tree[node,10]
            col=tree[node,11]
            if col<0 or col>15:continue
            cond=x[i,k,col].argmax()
            after=raw[i,k+1,0]
            first=raw[i,k,0];top=raw[i,k,cond]
            second=raw[i,k,np.argsort(-x[i,k,col])[1]]
            top2=raw[i,k+1,x[i,k+1,cond].argmax()]
            keys={'token0':(tok,first),'tokenc':(tok,top),'cond':(top,second),'next':(top,top2),'unary':(first,after),'nextcond':(tok,top2),'nextu':(tok,after),'pair':(first,raw[i,k,1])}
            for label,key in keys.items():labels[label][key]=d.raw[i,2144+node]
    return [dict(name=d.name,tag=key,**{k:int(v) for k,v in c.items()}) for key,c in counts.items()]
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene'):rows+=assay(Task(name))
    save('witness/next/bridge.csv',rows)
    for r in rows:
        if r['name']=='scene':print(*r.values())
