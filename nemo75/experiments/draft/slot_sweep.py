def slot_sweep(prior,samples):
    base=torch.tensor(list(prior.values()),dtype=torch.float32)
    rows=[]
    for capacity in (296,309,340,368,380):
        for weight in (0,4,16,64,256):
            for global_sort in [False,True]:
                rates=[]
                for _,_,p,d in samples:
                    scores=base+weight*p
                    if global_sort:
                        mask=torch.zeros_like(scores)
                        mask.flatten()[scores.flatten().argsort(descending=True,stable=True)[:28*capacity]]=1
                    else:
                        mask=torch.zeros_like(scores)
                        mask.scatter_(1,scores.argsort(dim=1,descending=True,stable=True)[:,:capacity],1.)
                    rates.append(round(float((mask*d).sum()/d.sum()),4))
                rows.append(dict(slots=capacity,alpha=weight,shared=global_sort,hit=rates,mean=sum(rates)/len(rates)))
    for c in (296,309,340,368,380):
        print(max([r for r in rows if r['slots']==c],key=lambda r:r['mean']))
    (here/'experiments/draft/slot_sweep.json').write_text(json.dumps(rows,indent=2))
slot_sweep(mixprior,samples)
