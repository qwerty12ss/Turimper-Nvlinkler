from routes import *
def featurize(s,m):
    n=len(m['n'])-2;ii=np.arange(n)
    depth=m['tree'][:n,:,9]
    parents=m['tree'][:n,:,8]
    j=np.broadcast_to(np.arange(8),depth.shape)
    siblings=(parents[:,:,None]==parents[:,None,:])
    prior=((j[:,:,None]>j[:,None,:])&siblings).sum(2)
    children=(j[:,:,None]==parents[:,None,:]).sum(2)
    linear=m['rawtop'][ii[:,None],depth-1]==m['ids'][:n]
    agree=np.zeros_like(j)
    for t in range(1,8):agree[:,t]=linear[:,t]+agree[ii,parents[:,t]]
    c=m['n'][:n]
    # The first window has no prior result. Cumulative position and phase are known.
    prev=np.r_[0,c[:-1]][:,None]+0*j
    reason=(m['begin'][:n,None]<int(s['reasoning_tokens']))+0*j
    first=[j,depth,prior,children,siblings.sum(2),linear,agree,prev,reason,j-depth,(prior==0),depth*prev,depth*reason,prior*depth,linear*prior,children==0,agree==depth,linear*depth]
    X=[np.stack(first,axis=-1)[:,1:]]
    ex=m['experts'][:n,1:39]
    a=ex[:,:4]
    active=np.zeros((n,4,8,256),dtype=bool)
    active[ii[:,None,None,None],np.arange(4)[None,:,None,None],np.arange(8)[None,None,:,None],a]=True
    par=active[ii[:,None,None],np.arange(4)[None,:,None],parents[:,None,:]]
    extra=[]
    for feat in [active,active&active[:,:,:1],active&par,active&(active.sum(2,keepdims=True)==1)]:
        x=feat.sum(-1);extra.extend([x.mean(1),x.std(1)])
    X.append(np.concatenate([X[0],np.stack(extra,axis=-1)[:,1:]],axis=2))
    hits=np.zeros((n,8),bool)
    ok=np.arange(8)<c[:,None]
    hits[np.broadcast_to(ii[:,None],ok.shape)[ok],m['path'][:n][ok]]=True
    assert (hits.sum(1)==c).all()
    fee=traffic(ex);late=traffic(ex[:,4:])
    return X,hits[:,1:],children[:,1:]==0,parents,fee,late
def fit(X,y,T):
    x=X.reshape(-1,X.shape[-1]).astype(float);z=T.reshape(-1,T.shape[-1]).astype(float)
    mu=x.mean(0);sd=x.std(0).clip(1e-5)
    x=np.c_[(x-mu)/sd,np.ones(len(x))]
    z=np.c_[(z-mu)/sd,np.ones(len(z))]
    y=y.ravel()
    w=np.zeros(x.shape[1])
    for step in range(15):
        p=1/(1+np.exp(np.clip(-(x@w),-40,40)))
        g=x.T@(p-y)+w
        h=x.T@(x*(p*(1-p))[:,None])+np.eye(x.shape[1])
        dw=np.linalg.solve(h,g);w-=dw
        if np.max(abs(dw))<1e-7:break
    return (1/(1+np.exp(np.clip(-(z@w),-40,40)))).reshape(T.shape[:2]).clip(1e-8,1-1e-8)
def summarize(rows):
    for k,t in sorted({(x['k'],x['task']) for x in rows})+[('all','all')]:
        for policy in ('tree','tree_plus_4layers'):
            for cut in (.02,.04,.06):
                subset=[r for r in rows if (k=='all' or (r['k'],r['task'])==(k,t)) and r['policy']==policy and r['threshold']==cut]
                q={a:sum(r[a] for r in subset) for a in list(rows[0])[4:]}
                n=q['n'];origin=q['old'];kept=q['kept'];old=q['time_ms']
                new=dict(k=k,task=t,policy=policy,threshold=cut,n=n,active=q['active'],old=origin,kept=kept,nll=q['loss']/n/7,nll_leaf=q['loss_leaf']/q['leaves'],dropped=q['dropped'],dropped_per_window=q['dropped']/n,fp8_pct=100*q['removed']/q['fp8'],work_loss_pct=100*(1-kept/origin),break_even_us=1000*old*(1-kept/origin)/n)
                for tag,amt in [('gross',q['sensitive_ms']),('exposed',q['sensitive_only_ms'])]:
                    new[tag+'_change_pct']=100*(kept/origin*old/(old-amt)-1)
                    new[tag+'_saved_us']=amt/n*1000
                yield {a:round(v,7) if isinstance(v,float) else v for a,v in new.items()}
def main():
    data=[]
    for s in baseline:
        m=read(s)
        if m is None:continue
        data.append((s,*featurize(s,m)))
    rows=[]
    for s,x,hits,leaf,parents,fee,late in data:
        k,t=s['k'],s['task']
        period=float(s['window_ms'])
        n=len(hits);ii=np.arange(n)
        train=[d for d in data if d[0]['task']!=t]
        tab=list(csv.DictReader(open('exclusive.csv')))
        mode=[x for x in tab if k in x['tag'] and x['category']=='W13+W2']
        costFull=np.mean([float(r['union_us']) for r in mode])/1e3
        costOnly=np.mean([float(r['exclusive_us']) for r in mode])/1e3
        for model,policy in enumerate(('tree','tree_plus_4layers')):
            prob=fit(np.concatenate([d[1][model] for d in train]),np.concatenate([d[2] for d in train]),x[model])
            loss=-np.where(hits,np.log(prob),np.log1p(-prob))
            for cut in (.02,.04,.06):
                keep=np.c_[np.ones(n,bool),prob>=cut]
                for j in range(7,0,-1):keep[ii,parents[:,j]]|=keep[:,j]
                bits=(keep*(1<<np.arange(8))).sum(1)
                f=fee if model==0 else late
                gone=(f[:,255]-f[ii,bits]).sum()
                frac=gone/fee[:,255].sum()
                rows.append(dict(k=k,task=t,policy=policy,threshold=cut,n=n,active=(bits!=255).sum(),old=n+hits.sum(),kept=n+(hits&keep[:,1:]).sum(),loss=loss.sum(),loss_leaf=loss[leaf].sum(),leaves=leaf.sum(),dropped=(~keep).sum(),fp8=fee[:,255].sum(),removed=gone,time_ms=n*period,sensitive_ms=frac*n*costFull,sensitive_only_ms=frac*n*costOnly))
    tab=list(summarize(rows))
    save('predictor.csv',tab)
    for r in tab:
        if r['k']=='all':print(*[r[k] for k in ('policy','threshold','n','nll','nll_leaf','dropped','break_even_us','gross_saved_us','gross_change_pct','exposed_change_pct')])
if __name__=='__main__':main()
