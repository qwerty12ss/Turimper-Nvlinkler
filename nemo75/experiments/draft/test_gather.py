def compare_path(m,sample):
    prompt,actual,*_=sample
    results=[]
    for gather in (False,True,False):
        for t in m.refs:
            if hasattr(t,"upper"):t.gather_shards=gather
        cache.before_prefill()
        m.reset()
        m.clear_hist()
        bp.prefill(m,prompt[:-1])
        out=[m.step(prompt[-1])]
        results.append(m.logits.cpu())
        cache.init_scores(mixprior)
        while len(out)<len(actual):out.append(m.step(out[-1]))
        print('gather',gather,out==actual,next((i for i,(x,y) in enumerate(zip(out,actual)) if x!=y),None),flush=True)
    print([(a-results[0]).abs().max().item() for a in results])
    for t in m.refs:
        if hasattr(t,"upper"):t.gather_shards=True
