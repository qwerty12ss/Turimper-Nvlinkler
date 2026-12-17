from tree import *
def traffic(ex):
    # For every layer/expert pair, compute the 8-bit set of requesting rows.
    # An FP8 placeholder can add at most one spurious expert per layer of a subset.
    n=len(ex)
    bucket=np.zeros((n,256),dtype='i4')
    for start in range(0,n,128):
        chunk=ex[start:start+128]
        m=len(chunk)
        routed=np.zeros((m,ex.shape[1],256),dtype='u1')
        idx=(np.arange(m)[:,None,None,None],np.arange(ex.shape[1])[None,:,None,None],chunk)
        np.bitwise_or.at(routed,idx,(1<<np.arange(8,dtype='u1'))[None,None,:,None])
        idx=routed.reshape(m,-1).astype(int)+np.arange(m)[:,None]*256
        count=np.bincount(idx.ravel(),minlength=m*256).reshape(m,-1)
        count[:,0]=0
        bucket[start:start+m]=count
    masks=np.arange(256)
    cost=bucket@((masks[:,None]&masks)!=0).astype('i4')
    for i in [0,n//2,n-1]:
        for mask in [1,9,31,255]:
            rows=(mask&(1<<np.arange(8)))!=0
            assert cost[i,mask]==sum(len(np.unique(layer[rows])) for layer in ex[i])
    return cost
def analyze_routes(s,m):
    k,t=s['k'],s['task']
    n=len(m['n'])-2
    ii=np.arange(n)
    ex=m['experts'][:n,1:39]
    assert 0<=ex.min() and ex.max()<256
    tree=m['tree'][:n]
    depth=tree[:,:,9]
    c=m['n'][:n]
    prev=np.r_[8,c[:-1]]
    reasoning=m['reason'][:n]
    pos=m['begin'][:n]
    path=m['path'][:n]
    period=float(s['window_ms'])
    tab=list(csv.DictReader(open('exclusive.csv')))
    mode=[x for x in tab if k in x['tag'] and x['category']=='W13+W2']
    # Unscaled CUPTI time used as a deliberately optimistic sensitivity scenario.
    costFull=np.mean([float(x['union_us']) for x in mode])/1e3
    costOnly=np.mean([float(x['exclusive_us']) for x in mode])/1e3
    fee=traffic(ex)
    pathmask=np.where(np.arange(8)<c[:,None],1<<path,0).sum(axis=1)
    # Secondary mask selection uses only known tree depth and previous length.
    policies={'oracle_path':pathmask}
    for size in (3,4,5,6):
        prefix=np.full(n,(1<<(size+1))-1)
        policies['K'+str(size)]=prefix
        dmask=np.where(depth<=size,1<<np.arange(8),0).sum(axis=1)
        policies['depth'+str(size)]=dmask
        policies['short'+str(size)]=np.where((prev<=2)&reasoning,prefix,255)
        policies['shortDepth'+str(size)]=np.where((prev<=2)&reasoning,dmask,255)
    stats=[]
    for name,bits in policies.items():
        enabled=(bits[:,None]&(1<<np.arange(8)))!=0
        assert np.all(enabled[:,0]) and np.all(~enabled[:,1:]|enabled[ii[:,None],tree[:,1:,8]])
        kept=(enabled[ii[:,None],path]&(np.arange(8)<c[:,None])).sum(1)
        assert np.all(kept<=c)
        if name=='oracle_path':assert np.array_equal(kept,c)
        # Exclude terminal windows. Unmodified rows cost exactly the reference.
        for section,v in [('all',np.ones(n,bool)),('reasoning',reasoning),('after_short',(prev<=2)&reasoning),('answer',~reasoning)]:
            gross=fee[v,255].sum()
            new=fee[ii[v],bits[v]].sum()
            active=int((bits[v]!=255).sum())
            extra=38*active
            guaranteed=gross-new
            upper=guaranteed+extra
            ratio=kept[v].sum()/c[v].sum()
            count=int(v.sum())
            stats.append(dict(k=k,task=t,section=section,policy=name,n=count,active=active,old=c[v].sum(),kept=kept[v].sum(),rows=enabled[v].sum(),fp8=gross,removed=guaranteed,removed_high=upper,time_ms=count*period,required_ms=(1-ratio)*period*count,sensitive_ms=guaranteed/gross*costFull*count,sensitive_only_ms=guaranteed/gross*costOnly*count,sensitive_more_ms=upper/gross*costFull*count))
    return stats
def aggregate_routes(rows):
    for k,t in sorted({(x['k'],x['task']) for x in rows})+[('all','all')]:
        for phase in ('all','reasoning','after_short','answer'):
            for policy in sorted(set(r['policy'] for r in rows)):
                subset=[r for r in rows if (k=='all' or (r['k'],r['task'])==(k,t)) and r['section']==phase and r['policy']==policy]
                q={a:sum(r[a] for r in subset) for a in list(rows[0])[4:]}
                n=q['n'];origin=q['old'];kept=q['kept'];old=q['time_ms']
                save=q['sensitive_ms'];save_ex=q['sensitive_only_ms'];high=q['sensitive_more_ms']
                delta=q['required_ms']
                new=dict(k=k,task=t,section=phase,policy=policy,n=n,active=q['active'],old=origin,kept=kept,rows=q['rows']/n,fp8=q['fp8']/n,removed=q['removed']/n,removed_high=q['removed_high']/n,fp8_pct=100*q['removed']/q['fp8'],work_loss_pct=100*(1-kept/origin),break_even_us=1000*old*(1-kept/origin)/n,ms_equiv_us=1000*save/n,ms_only_us=1000*save_ex/n,opti_us=1000*high/n)
                for tag,amt in [('gross',save),('exposed',save_ex),('opt',high)]:
                    new[tag+'_change_pct']=100*(kept/origin*old/(old-amt)-1)
                yield {a:round(v,5) if isinstance(v,float) else v for a,v in new.items()}
if __name__=='__main__':
    rows=[]
    for s in baseline:
        m=read(s)
        if m is None:continue
        rows.extend(analyze_routes(s,m))
    tab=list(aggregate_routes(rows))
    save('routes.csv',tab)
    for r in tab:
        if r['k']!='all' or r['section'] not in ('all','after_short') or r['policy'] not in ('K4','K5','K6','depth4','depth5','depth6','short4','short6','oracle_path'):continue
        print(*(r[k] for k in ('section','policy','n','old','kept')),*[round(r[f],2) for f in ('rows','fp8_pct','break_even_us','ms_equiv_us','ms_only_us','gross_change_pct','exposed_change_pct')])
