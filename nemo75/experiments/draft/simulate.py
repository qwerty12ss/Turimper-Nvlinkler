def simulate(tracks,base,step=4):
    base=torch.tensor(list(base.values()),dtype=torch.int32)
    rows=[]
    for capacity in (296,309,340,368,380):
        counts=base.flatten().argsort(descending=True,stable=True)[:28*capacity]
        mask=torch.zeros_like(base)
        mask.flatten()[counts]=1
        limit=mask.sum(-1)
        for q,a in [(0,0),(16,0),(64,0),(0,128),(16,64),(64,64),(16,256),(64,256),(64,1024),(64,4096)]:
            hit=[]
            moved=[]
            for pf,seq in tracks:
                chunk=torch.stack([s.sum(0) for s in seq.split(step)])
                prior=base+q*pf
                past=chunk.cumsum(0)-chunk
                score=prior[None]+past*a
                # Break ties by expert number within a layer.
                order=(score*512-torch.arange(512)).argsort(dim=-1,descending=True)
                slots=torch.empty_like(order)
                slots.scatter_(2,order,torch.arange(512).expand_as(order))
                hot=slots<limit[None,:,None]
                use=(chunk>0)
                hit.append(round(float((hot*use).sum()/use.sum()),5))
                moved.append(int((hot[0].int()-mask).abs().sum())//2)
            rows.append(dict(slots=capacity,alpha=q,beta=a,hit=hit,prompt_copies=moved,mean=sum(hit)/len(hit)))
    for c in (296,309,340,368,380):
        print(max([r for r in rows if r['slots']==c],key=lambda r:r['mean']))
    (here/'experiments/draft/simulate.json').write_text(json.dumps(rows,indent=2))
simulate(tracks,mixprior)
