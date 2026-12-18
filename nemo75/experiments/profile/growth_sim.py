"""Plan optional pages without displacing base addresses or changing the verifier."""
from pathlib import Path
import numpy as np
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.draft.forecast import load,simulate,decide,state
from experiments.profile.doc_report import split_counts,candidates

def experiment():
    a=np.load(state/'prefill_cal.npz')
    validation=a['counts'][a['family']>=4]>0
    trained=a['counts'][a['family']<4]
    traces,prior,_=load('policy_eval')
    p=candidates(a,8)
    base=split_counts(prior,304)
    rows=[]
    for avg in (320,328,344):
        for weight in (0,.25,.5,.75,1):
            for source in ('initial','all'):
                hits=np.mean(trained[:,0]>0,axis=0) if source=='initial' else np.mean(trained>0,axis=(0,1))
                freq=prior.astype(float)
                freq[:6]*=2
                # Marginal allocation is by the score of the next resident page.
                priority=np.sort((weight*hits+(1-weight)*np.log1p(freq)/np.log1p(freq).max()+.00001*np.log1p(freq)),axis=1)[:,::-1]
                priority[np.arange(512)<base[:,None]]=np.inf
                cap=np.bincount(np.argsort(-priority.ravel(),kind="stable")[:avg*len(base)]//512,minlength=len(base)).astype('i')
                if not weight:
                    assert np.array_equal(cap,split_counts(prior,avg))
                hot=decide(p,cap)
                pre=decide(p,cap+(512-cap)//5)
                fetch=(validation&~hot).sum((2,3))
                reads=(validation&~pre).sum((2,3))+(pre&~hot).sum()
                cold=[]
                for tails,calls in traces:
                    scores=(prior+tails[4096]*(8192/3840)).astype('i')
                    misses=simulate(calls,hot,scores,128,cap)
                    cold.append(int(misses.sum()))
                row=dict(capacity=avg,source=source,w=weight,pp=fetch.mean(0).round(1).tolist(),
                         cost=reads.mean(0).round(1).tolist(),decode=round(np.mean(cold),2),slots=cap.tolist())
                rows.append(row)
                print(avg,source,weight,row['pp'][0],row['cost'][2],row['cost'][4],row['decode'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':experiment()
