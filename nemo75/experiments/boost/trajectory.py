"""One step per target token. Keep only match lengths and confidence traces."""
def trajectory(text,tag,limit=768):
    ctrl=observe(text,0,limit)
    traces=[]
    def replay(out,limit,eos,*args):
        p,v=s.spec.draft,s.spec.verifier
        p.start_request()
        while len(out)<limit and out[-1]!=eos:
            p.suggest(out[-1],0,5)
            guesses=v.tokens[1:6].tolist()
            gaps=p.result.tolist()
            assert all(i>=0 for i in gaps)
            traces.append((guesses,gaps))
            m.lib.verify_at(2,m.pos)
            v.pending=2
            out.append(v.logits[0].argmax().item())
            v.commit(1)
        return {}
    s.request_depth=5
    s.spec.decode=replay
    try:
        r=s.ask(text,limit=limit,raw=True,reuse=True)
    finally:
        del s.spec.decode
    assert ctrl['sha256']==r['sha256']
    labels=[]
    for j,(guesses,gaps) in enumerate(traces,1):
        matched=0
        for a,b in zip(guesses,r['ids'][j:]):
            if a!=b or b==s.eos:break
            matched+=1
        labels.append([matched,*[round(x,4) for x in gaps]])
    (lab/(tag+'.json')).write_text(json.dumps(dict(control=ctrl,rows=labels)))
    print(time.strftime('%T'),tag,len(traces),Counter(x[0]for x in labels),flush=True)
def trajectory_suite(n=3840,limit=512):
    for i in range(8):
        s.prefix=None
        trajectory(prompt(n,i),'replay_'+str(n)+'_'+str(i),limit)
