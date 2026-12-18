"""Measure whether a second margin or a dynamically longer MTP path pays for its cost."""
from decode.verify import Verifier
from decode.resident import Residency
from decode.propose import Proposer
import types
from collections import Counter

def reset_spec(width=4,boost=2048,period=32,tail=0):
    global cache,v,pr
    sync()
    sp=session.spec
    weights=sp.draft.draft
    session.prefix=None
    m.reset()
    m.lib.release_verify()
    cache=m.residency=session.residency=Residency(m,m.prior,width=width,boost=boost)
    cache.period=period
    cache.tail_weight=tail
    m.lib.capture(1)
    v=sp.verifier=Verifier(m,width)
    pr=sp.draft=Proposer(m,v,weights,mode=4)
    torch.cuda.empty_cache()
    memory()

def dynamic(self,out,limit,eos):
    m=self.model
    v=self.verifier
    p=self.draft
    row=windows=proposals=matches=sent=0
    start,second,extend_at,third,history,*skip=self.choice
    prev=[]
    bins=Counter()
    while len(out)<limit and out[-1]!=eos:
        remaining=limit-len(out)
        if remaining==1:
            out.append(m.step(out[-1]))
            break
        if cache.period and windows and windows%cache.period==0:
            cache.age()
        p.suggest(out[-1],row,1)
        depth=1
        g=p.result[0].item()
        # After consuming the anchor the target step has the next boundary.
        # The draft has already written the current anchor at pos-1.
        if skip and g<skip[0]:
            out.append(m.step(out[-1]))
            p.boot()
            bins[0,0]+=1
            row=0
            windows+=1
            continue
        cutoff=start
        if history and len(prev)==16:
            if sum(prev)<5:cutoff=max(start,5)
            if sum(prev)>10:cutoff=min(start,1.5)
        if remaining>2 and g>=cutoff:
            p.extend(1)
            sent+=1
            g2=p.result[1].item() if second>=0 or extend_at<1000 else 0
            if g2>=second:
                depth=2
                if remaining>3 and g2>=extend_at and g>=extend_at*.66:
                    p.extend(2)
                    sent+=1
                    if p.result[2].item()>=third:depth=3
        m.lib.verify_at(depth+1,m.pos)
        v.pending=depth+1
        pred=v.logits[:depth+1].argmax(-1).tolist()
        guesses=v.tokens[1:depth+1].tolist()
        row=0
        while row<depth and pred[row]!=eos and guesses[row]==pred[row]:row+=1
        v.commit(row+1)
        out.extend(pred[:row+1])
        bins[depth,row]+=1
        windows+=1
        proposals+=depth
        matches+=row
        if history and depth>=2:prev=(prev+[int(row>=2)])[-16:]
    return dict(windows=windows,proposals=proposals,accepted=matches,extra_sent=sent,
                histogram={str(k):v for k,v in bins.items()})

def run_adaptive(indices=range(8),limit=384,repeat=2):
    rows=[]
    choices=[(2.5,-1,1000,0,False),(2.5,.75,1000,0,False),(2.5,1.5,1000,0,False),
             (4,.75,1000,0,False),(2.5,.75,5,1,False),(2.5,.75,8,2,True),(2.5,.75,1000,0,True),
             (2.5,-1,1000,0,False,.25),(2.5,-1,1000,0,False,1.)]
    reset_spec()
    session.spec.decode=types.MethodType(dynamic,session.spec)
    for i in indices:
        session.prefix=None
        session.spec.choice=choices[0]
        text=fixed_input(session,here,i,3840)
        session.ask(text,limit,reuse=True)
        session.decode=Session.decode.__get__(session)
        try:ref=session.ask(text,limit,reuse=True)
        finally:del session.decode
        for rep in range(repeat):
            for choice in choices[::1 if (rep+i)%2==0 else -1]:
                session.spec.choice=choice
                r=session.ask(text,limit,reuse=True)
                assert r['sha256']==ref['sha256']
                r.pop('text')
                r.update(id=i,trial=rep,setting=choices.index(choice),choice=choice,miss=cache.check()[0])
                rows.append(r)
                print('adapt',i,rep,r['setting'],r['windows'],r['decode_tps'],r['miss'],flush=True)
                (here/'experiments/draft/adaptive.json').write_text(json.dumps(rows,indent=2))
    del session.spec.decode
    cache.check(True)
    return rows
