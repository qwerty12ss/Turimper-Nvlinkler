"""Offline estimate of excess prefetches, using held-out input routing traces."""
from pathlib import Path
import numpy as np
import json
a=np.load(Path.home()/'.local/state/nemo75/prof/policy_eval.npz')
hist=a['prior']
order=np.argsort(-hist,axis=1,kind='stable')
counts=np.sort(hist,axis=1)[:,::-1].astype(float)
counts[:6]*=2
counts[:,:224]=np.inf
prompts=[a['in'+str(i)] for i in range(8)]
rows=[]
for n in [512,1024,1337,2048,3839]:
    avg=336 if n<=2048 else 320
    slots=np.bincount(np.argsort(-counts.flatten(),kind='stable')[:28*avg]//512,minlength=28)
    use=np.array([[np.bincount(layer[:n].flatten(),minlength=512)>0 for layer in prompt] for prompt in prompts])
    hit=np.take_along_axis(use.mean(0),order,axis=1)
    summary=[]
    for i,cap in enumerate(slots):
        cold=hit[i,cap:]
        k=int(.2*len(cold))
        q=dict(n=n,i=int(a['layers'][i]),cap=int(cap),cold=round(cold.sum(),2),k=k,pref=round(cold[:k].sum(),2),
               missed=round(cold[k:].sum(),2),extra=round(k-cold[:k].sum(),2))
        summary.append(q)
    print(n,*[(key,round(sum(q[key] for q in summary))) for key in ('cold','k','pref','extra')])
    if n==1024:
        print('layer, resident, needed, prefetched, useful, uncovered, wasted')
        for q in summary:print(*list(q.values())[1:])
    rows.extend(summary)
Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2))
