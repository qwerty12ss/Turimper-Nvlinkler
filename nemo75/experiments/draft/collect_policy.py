"""Private calibration traces for replacement policies. Retain route counts only."""
def collect_policy(m,session,indices,tag,size=3840,limit=384):
    import numpy as np
    import batch.prefill as pf
    cache=m.residency
    v=session.spec.verifier
    inputs=[]
    decodes=[]
    report=[]
    for i in indices:
        session.prefix=None
        prompt=fixed_input(session,here,i,size)
        pre={}
        before=pf.organize
        prev=v.commit
        records=[]
        initial=[]
        def organize(ids):
            pre[len(pre)]=ids.to(dtype=torch.int16)
            return before(ids)
        def snap():
            return [torch.stack([x for x in m.hist.values() if x.device.index==d]) for d in (0,1)]
        def observe(n):
            prev(n)
            records.append(snap())
        pf.organize=organize
        v.commit=observe
        try:
            tokens=session.encode(prompt,'low')
            first,cached=session.prompt(tokens,True,limit)
            assert cached==0
            initial=snap()
            out=[first]
            details=session.decode(out,limit)
        finally:
            pf.organize=before
            del v.commit
        assert len(pre)==28
        inputs.append(torch.stack([x.cpu() for x in pre.values()]).numpy())
        windows=torch.cat([torch.stack([pair[d] for pair in [initial]+records]).cpu() for d in (0,1)],dim=1).diff(dim=0)
        assert windows.amin()>=0 and windows.amax()<=3
        assert all(w.sum(1).min()==w.sum(1).max() for w in windows)
        decodes.append(windows.byte().numpy())
        miss=cache.check()[0]
        report.append(dict(id=i,input=size,output=len(out),miss=miss,**details))
        print("training routes",i,size,len(out),len(windows),miss,flush=True)
    data={f"in{j}":a for j,a in enumerate(inputs)}
    data.update({f"out{j}":a for j,a in enumerate(decodes)})
    data['layers']=np.array(list(m.hist))
    data['prior']=np.array([m.prior[str(i)] for i in m.hist])
    data['slots']=np.array([m.banks[i][0].capacity for i in m.hist])
    np.savez_compressed(STATE/'prof'/(tag+'.npz'),**data)
    (here/'experiments/draft'/(tag+'.json')).write_text(json.dumps(report,indent=2))

def train_prompts():
    import ast
    train=ast.literal_eval(ast.parse((here/'experiments/draft/routes.py').read_text()).body[1].value)
    old=NEW[:]
    try:
        NEW[:]=train
        collect_policy(m,session,range(len(train)),'policy_train')
    finally:
        NEW[:]=old

train_prompts()
collect_policy(m,session,range(8),'policy_eval')
