"""Fit layer budgets using only a calibration bank. Compare on separate routes."""
import numpy as np
from pathlib import Path
import json
from forecast import load,simulate,decide

def price(tag,prior,capacity):
    traces,_,_=load(tag)
    initial=decide(prior,capacity)
    profile=[]
    for tail,calls in traces:
        recent=prior+tail[32]*16
        active=tail[4096]>0
        hot=decide(np.where(initial|active,recent,-1),capacity)
        d=simulate(calls,hot,recent,2048,capacity,32)
        prompt=(active&~initial).sum(1)
        pred=(d>0).sum(0)
        profile.append([d.sum(0),d.sum(0)-pred,prompt,np.maximum(prompt-90,0)])
    return np.mean(profile,axis=0)

def curves(tag,prior):
    traces,_,_=load(tag)
    rows=[]
    for n in range(160,513,8):
        capacity=np.full(28,n,dtype=np.int32)
        initial=decide(prior,capacity)
        stats=[]
        for tail,calls in traces:
            recent=prior+tail[32]*16
            active=tail[4096]>0
            hot=decide(np.where(initial|active,recent,-1),capacity)
            d=simulate(calls,hot,recent,2048,capacity,32)
            pp=(active&~initial).sum(1)
            stats.append([d.sum(0),d.sum(0)-(d>0).sum(0),pp,np.maximum(pp-90,0)])
        rows.append(np.mean(stats,axis=0))
    return np.array(rows)

def budgets(loss,budget):
    # Dynamic programming with exact total and an eight-slot step.
    size=(budget-160)*28//8
    costs=np.full(size+1,np.inf)
    costs[0]=0
    picks=[]
    for layer in loss.T:
        new=np.full((len(layer),size+1),np.inf)
        for i,c in enumerate(layer):new[i,i:]=costs[:size+1-i]+c
        picks.append(new.argmin(0))
        costs=new.min(0)
    res=[]
    for choose in picks[::-1]:
        k=choose[size]
        size-=k
        res.append(160+8*k)
    assert size==0
    return np.array(res[::-1],dtype=np.int32)

def fit():
    train,prior,base=load('policy_train')
    f=curves('policy_train',prior)
    programs={}
    for n in (304,312,320,328):
        programs[n]={}
        for name,loss in {'miss':f[:,0],'cost':f[:,0]+f[:,1],'both':f[:,0]+f[:,1]+2*f[:,3],'stall':f[:,0]+f[:,1]+6*f[:,3]}.items():
            programs[n][name]=budgets(loss,n)
        for alpha in (1,1.3,1.6,2.,2.5):
            scores=np.sort(prior,axis=1)[:,::-1].astype(float)
            scores[:6]*=alpha
            scores[:,:224]=np.inf
            programs[n][str(alpha)]=np.bincount((-scores).ravel().argsort(kind='stable')[:n*28]//512,minlength=28)
    data=[]
    for budget,layouts in programs.items():
        for name,cap in layouts.items():
            row=dict(average=budget,method=name,slots=cap.tolist())
            for tag in ('train','eval'):
                row[tag]=np.round(price('policy_'+tag,prior,cap).sum(1),1).tolist()
            print(budget,name,row['train'],row['eval'],flush=True)
            data.append(row)
    Path(__file__).with_name('budget.json').write_text(json.dumps(data,indent=2))

if __name__=="__main__":fit()
