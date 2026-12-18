from decode.resident import Residency
def policy_test(m,samples,cache,weight=16):
    totals=[]
    for ids,tokens,_,_ in samples:
        cache.before_prefill()
        m.reset()
        m.clear_hist()
        bp.prefill(m,ids[:-1])
        first=m.step(ids[-1])
        cache.init_scores(mixprior,weight)
        out=[first]
        t=time.perf_counter()
        for _ in range(len(tokens)-1):out.append(m.step(out[-1]))
        dt=time.perf_counter()-t
        miss,total,replaced=cache.check()
        print('online',round(1-miss/total,4),replaced,round((len(tokens)-1)/dt,3),out==tokens,flush=True)
        assert out==tokens
        totals.append(dict(miss=miss,total=total,replaced=replaced,tps=(len(tokens)-1)/dt))
    return totals
