"""Estimate the lower transfer count attainable with different initial layouts."""
from pathlib import Path
import numpy as np
import json

root=Path.home()/'.local/state/nemo75/prof'
a=np.load(root/'prefill_cal.npz')
train=a['counts'][a['family']<4]
test=a['counts'][a['family']>=4]>0
prior=a['prior']
freq=np.mean(train>0,axis=0)
count=np.mean(train,axis=0)
base=np.log1p(prior)
scores={'prior':base,'doc8':base+8*freq.mean(0),'doc16':base+16*freq.mean(0),
        'short':base+12*freq[0],'weighted':base+8*(.6*freq[0]+.4*freq[1]),
        'cover':freq[0]+.001*base,'coverall':freq.mean(0)+.001*base,
        'tf':np.log1p(count[0])+.001*base}
results=[]

def top(data,n):
    order=np.argsort(-data,axis=-1,kind='stable')
    rank=np.argsort(order,axis=-1)
    return rank<n


def layout(average,rule,score):
    if rule=='uniform':return top(score,average)
    if rule=='default':
        values=prior.copy().astype(float)
        values[:6]*=2
    else:values=score.copy()
    fixed=top(values,224)
    values[fixed]=np.inf
    chosen=top(values.ravel(),average*len(values)).reshape(values.shape)
    if rule=='global':return chosen
    return top(score,chosen.sum(1,keepdims=True))


for capacity in (328,344,352,368,384,400,416):
    for name,p in scores.items():
        for rule in ('uniform','default','global'):
            slots=layout(capacity,rule,p)
            read=(test&~slots).sum((2,3))
            row=dict(capacity=capacity,rule=rule,score=name,
                     mean=read.mean(0).round(2).tolist(),worst=read.max(0).tolist(),
                     minimum=int(slots.sum(1).min()),maximum=int(slots.sum(1).max()))
            results.append(row)
    variants=[r for r in results if r['capacity']==capacity]
    basecase=next(r for r in variants if r['rule']=='default' and r['score']=='doc8')
    winner=min(variants,key=lambda r:r['mean'][0])
    print(capacity,basecase['mean'][0],winner['rule'],winner['score'],winner['mean'][0],winner['worst'][0])
Path(__file__).with_suffix('.json').write_text(json.dumps(results,indent=2))
