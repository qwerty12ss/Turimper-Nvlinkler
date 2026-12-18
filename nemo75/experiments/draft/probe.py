"""Full draft scores, previous-target priors, subset recall on synthetic text only.
No requests from other users. Raw candidate IDs stay outside the source tree."""
import ast,hashlib
import numpy as np
from decode.propose import Proposer

def collect_features(m,session,split,indices,limit=384):
    v=session.spec.verifier
    p=Proposer(m,v,session.spec.draft.draft,mode=0,path=STATE/'prof/probe.so')
    previous_draft=session.spec.draft
    session.spec.draft=p
    p.lib.probe.restype=C.c_char_p
    scores=torch.empty(262144,device=1)
    records=[]
    summaries=[]
    refs=json.loads((here/'experiments/draft/promotion.json').read_text())
    def observe(j,previous):
        error=p.lib.probe(C.c_void_p(scores.data_ptr()))
        if error:raise RuntimeError(error)
        # Compare full head and group-wise approximations. Simulate subsets
        # on the very same hidden state, without changing upcoming target IDs.
        vals,ids=scores.topk(64)
        prior=previous[ids]-previous.max()
        probs=scores.softmax(0)
        entropy=torch.special.entr(probs).sum()
        features=torch.stack((p.result[j].to(1),probs.max(),entropy,vals[0]-vals[1],vals[0]))
        allowed=[]
        for width in (4096,8192,16384,32768,65536):
            z=previous.view(2,-1,width)
            best=z.amax(1)
            mask=previous[ids]==best[ids//131072,ids%width]
            allowed.append(mask)
        return torch.cat((features,ids.float(),vals,prior,*[r.float() for r in allowed])).cpu()
    for i in indices:
        session.prefix=None
        ids=session.encode(fixed_input(session,here,i,3840),'low')
        token,_=session.prompt(ids,True,limit+4)
        out=[token]
        row=0
        start=len(records)
        while len(out)<limit and out[-1]!=session.eos:
            p.suggest(out[-1],row,1)
            x=observe(0,v.logits[row])
            p.extend(1)
            y=observe(1,v.logits[row])
            guesses=v.tokens[1:3].tolist()
            assert all(g==int(o[5]) or float(o[3])==0 for g,o in zip(guesses,(x,y)))
            m.lib.verify_at(3,m.pos)
            v.pending=3
            pred=v.logits[:3].argmax(-1).tolist()
            row=0
            while row<2 and guesses[row]==pred[row] and pred[row]!=session.eos:row+=1
            for j,r in enumerate((x,y)):
                if j<=row:
                    head=torch.tensor([i,len(out),j,out[-1],pred[j],int(row>j),int(row==2)])
                    records.append(torch.cat((head.float(),r)))
            v.commit(row+1)
            out.extend(pred[:min(row+1,limit-len(out))])
        data=torch.stack(records)
        sha=hashlib.sha256(bytes(torch.tensor(out,dtype=torch.int32).numpy())).hexdigest()
        if split=='eval':
            assert sha==next(r['cold']['sha256'] for r in refs if r['id']==i)
        summary=dict(split=split,id=i,sha256=sha,output=len(out),measurements=len(records)-start)
        print('probe',summary,flush=True)
        summaries.append(summary)
        np.save(STATE/'prof'/('probe_'+split+'.npy'),data.numpy())
        (here/'experiments/draft'/('probe_'+split+'.json')).write_text(json.dumps(summaries,indent=2))
    session.spec.draft=previous_draft
    session.spec.draft.configure(4)
    cache.check(True)

def probe_features():
    old=NEW[:]
    try:
        NEW[:]=ast.literal_eval(ast.parse((here/'experiments/draft/routes.py').read_text()).body[1].value)
        collect_features(m,session,'train',range(len(NEW)))
    finally:NEW[:]=old
    collect_features(m,session,'eval',range(8))

probe_features()
