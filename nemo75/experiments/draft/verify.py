from decode.verify import Verifier
def check_win(m,v,n=4,base=0):
    ids=[1,36,3745,69242,1322,7435][:n]
    m.reset()
    bi.reserve(m,base+n+1)
    if base:bp.prefill(m,session.encode(docs*3,'low')[:base])
    snap=bsession.snapshot()
    ref=[]
    states=[]
    for token in ids:
        m.step(token)
        ref.append(m.logits.clone())
        states.append(bsession.snapshot())
    sync()
    target=torch.stack(ref)
    for k in sorted({1,n//2,n}):
        bsession.restore(snap,base)
        draft=v.predict(ids)
        v.commit(k)
        delta=(target-v.logits[:n]).abs()
        same=all(torch.equal(t,x) for i,ls in states[k-1].items() for t,x in zip(ls,bsession.recurrent[i]))
        print('compare',base,n,k,draft,target.argmax(1).tolist(),delta.max().item(),same)
        if not same:
            print([(i,[(t-x).abs().max().item() for t,x in zip(ls,bsession.recurrent[i])]) for i,ls in states[k-1].items()][:3])
        assert same and torch.equal(target,v.logits[:n])
    m.reset()

def speed_win(m,v,n=4,count=40,ids=None):
    if ids is None:ids=session.encode(docs*2,'low')
    m.reset()
    m.clear_hist()
    for i in range(3):v.predict(ids[:n]);v.commit(n)
    t=time.perf_counter()
    for i in range(count):
        v.predict(ids[n*i:n*i+n]);v.commit(n)
    dt=(time.perf_counter()-t)/count
    print(n,round(dt*1000,3),'ms',round(n/dt,2),'max_tps',round(m.hit_rate(),4))
