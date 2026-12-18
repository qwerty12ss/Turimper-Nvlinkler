"""Measure recovery opportunity for a sibling branch on held-out prompts."""
def alternatives(session):
    import hashlib
    trained=session.spec
    old=trained.draft
    alt=Proposer(m,trained.verifier,old.draft,mode=4,path=STATE/'prof/branch/draft.so')
    trained.draft=alt
    details=[]
    refs=json.loads((here/'experiments/profile/local_cross.json').read_text())
    for i in range(len(refs)):
        prompt=fixed_input(session,here,i,3840)
        session.prefix=None
        tokens=session.encode(prompt,'low')
        first,_=session.prompt(tokens,True,256)
        v=trained.verifier
        obs=[]
        out=[first]
        row=0
        while len(out)<256 and out[-1]!=session.eos:
            rem=256-len(out)
            if rem==1:
                out.append(m.step(out[-1]))
                break
            alt.suggest(out[-1],row,1)
            gap=alt.result[0].item()
            backup=int(alt.result[4].item())
            depth=1
            if rem>2 and gap>=trained.threshold:
                alt.extend(1)
                depth=2
            start=time.perf_counter()
            m.lib.verify_at(depth+1,m.pos)
            v.pending=depth+1
            pred=v.logits[:depth+1].argmax(-1).tolist()
            guesses=v.tokens[1:depth+1].tolist()
            elapsed=(time.perf_counter()-start)*1000
            row=0
            while row<depth and pred[row]!=session.eos and guesses[row]==pred[row]:row+=1
            v.commit(row+1)
            obs.append([round(gap,4),row,depth,int(pred[0]==backup),round(elapsed,4)])
            out.extend(pred[:row+1])
        digest=hashlib.sha256(bytes(torch.tensor(out,dtype=torch.int32).numpy())).hexdigest()
        assert digest==refs[i]['direct']['sha256']
        print('branch',i,len(obs),sum(o[3] for o in obs if o[2]==1),sum(o[2]==1 for o in obs),flush=True)
        details.append(dict(id=i,sha256=digest,obs=obs))
        (here/'experiments/draft/opportunity.json').write_text(json.dumps(details))
    trained.draft=old
    old.configure(4)
alternatives(session)
run('experiments/draft/promotion.py')
