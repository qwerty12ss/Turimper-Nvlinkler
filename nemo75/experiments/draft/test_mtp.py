from decode.propose import Proposer

def test_spec(pr,samples,depth=2,poison=False,save=None,gap=None,observe=False):
    v=pr.v
    m=v.m
    reports=[]
    for prompt,actual,*_ in samples:
        cache.before_prefill()
        m.reset()
        m.clear_hist()
        bi.reserve(m,len(prompt)+len(actual)+6)
        pr.index.reserve(len(prompt)+len(actual)+6,0)
        h=bp.prefill(m,prompt[:-1],return_hidden=True)
        if poison:pr.index.kv.fill_(torch.nan);pr.index.keys.fill_(torch.nan)
        pr.seed(prompt[1:],h)
        out=[m.step(prompt[-1])]
        assert out[0]==actual[0]
        cache.init_scores(mixprior)
        pr.boot()
        row=0
        pr.suggest(out[-1],row,depth)
        m.lib.verify_at(depth+1,m.pos)
        pr.boot()
        totals=[]
        features=[]
        max_depth=depth
        t0=time.perf_counter()
        while len(out)<len(actual):
            a=time.perf_counter()
            depth=max_depth
            pr.suggest(out[-1],row,depth if gap is None else 1)
            if gap is not None:
                depth=1
                while depth<max_depth and pr.result[depth-1].item()>=gap[depth-1]:
                    pr.extend(depth)
                    depth+=1
            b=time.perf_counter()
            m.lib.verify_at(depth+1,m.pos)
            v.pending=depth+1
            pred=v.logits[:depth+1].argmax(-1).tolist()
            guesses=v.tokens[1:depth+1].tolist()
            c=time.perf_counter()
            done=1
            while done<=depth and guesses[done-1]==pred[done-1]:done+=1
            done=min(done,len(actual)-len(out))
            out.extend(pred[:done])
            if observe:features.append((pr.result[:depth].tolist(),done))
            if poison:
                assert torch.isfinite(pr.index.kv[:m.pos+depth-1]).all()
                assert torch.isfinite(pr.index.keys[:m.pos+depth-1]).all()
                assert torch.isfinite(pr.result[:depth]).all()
            v.commit(done)
            row=done-1
            d=time.perf_counter()
            totals.append((b-a,c-b,d-c,done))
        dt=time.perf_counter()-t0
        assert out==actual, next(i for i,(x,y) in enumerate(zip(out,actual)) if x!=y)
        depth=max_depth
        stats=cache.check()
        avg=[round(1000*sum(f)/len(f),3) for f in zip(*totals)]
        row=dict(depth=depth,tps=round((len(out)-1)/dt,3),n=len(out),proposal_ms=avg[0],target_ms=avg[1],
                 commit_ms=avg[2],mean_accepted=avg[3]*.001,windows=len(totals),cache=stats,identical=True)
        print(row,flush=True)
        if observe:row["features"]=features
        reports.append(row)
        if save:(here/'experiments/draft'/save).write_text(json.dumps(reports,indent=2))
    return reports
