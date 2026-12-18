"""What can be saved on documents not used to compute the profile?"""
from pathlib import Path
import numpy as np
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.draft.forecast import load,simulate,decide,state

def split_counts(prior,slots):
    scores=np.sort(prior,axis=1)[:,::-1].astype(float)
    scores[:6]*=2
    scores[:,:224]=np.inf
    return np.bincount(np.argsort(-scores.flatten(),kind='stable')[:slots*len(prior)]//512,minlength=len(prior))

def candidates(a,alpha):
    active=np.mean(a['counts'][a['family']<4]>0,axis=(0,1))
    return np.rint(1024*(np.log1p(a['prior'])+alpha*active)).astype('i')

def compare():
    a=np.load(state/'prefill_cal.npz')
    validation=a['counts'][a['family']>=4]>0
    families=a['family'][a['family']>=4]
    traces,prior,_=load('policy_eval')
    assert np.array_equal(prior,a['prior'])
    report=[]
    for avg in (320,336,352):
        cap=split_counts(prior,avg)
        for alpha in (0,.25,.5,1,2,4,8,16):
            p=candidates(a,alpha)
            hot=decide(p,cap)
            pre=decide(p,cap+(512-cap)//5)
            cold=(validation&~hot).sum((2,3))
            cost=(validation&~pre).sum((2,3))+(pre&~hot).sum()
            dec=[]
            for tails,calls in traces:
                scores=(prior+tails[4096]*(8192/3840)).astype('i')
                misses=simulate(calls,hot,scores,128,cap)
                dec.append(int(misses.sum()))
            result=dict(avg=avg,alpha=alpha,miss=np.round(cold.mean(0),2).tolist(),
                reads=np.round(cost.mean(0),2).tolist(),families=[np.round(cost[families==j].mean(0),2).tolist() for j in (4,5,6)],
                decode=dec)
            print(avg,alpha,*[round(x) for x in result['reads']],round(np.mean(dec)))
            report.append(result)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':compare()
