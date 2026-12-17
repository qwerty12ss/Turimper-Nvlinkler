"""Fit H10 probabilities and ranking from laboratory d7 telemetry, entirely on CPU.

Fits two stages. First estimates P(target in the 16 candidates | prefix, features)
with beta-binomial shrinkage. Second estimates q(candidate | hit, features) using
two residual features and grouped softmax likelihood. The emitted 60 floats
contain no IDs, embeddings, sample labels, or prompt text.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def read(path):
    a = np.load(path,allow_pickle=False)
    if a.ndim != 2 or not (a.shape[0]>0 and a.shape[1]==36 and np.isfinite(a).all()):
        raise ValueError(f'Bad H10 captured features {path.name} {a.shape}')
    if not ((a[:,:4] == np.rint(a[:,:4])).all() and (a[:,:4]>=[0,-1,0,0]).all()
            and (a[:,:4]<=[55,15,4,1]).all() and (a[:,20:]>=-2).all() and (a[:,20:]<=2).all()
            and (a[:,4:20]<=.001).all()):
        raise ValueError(f'Out-of-range H10 data {path.name}')
    if not ((a[a[:,3]==1,1]>=0).all() and (a[a[:,3]==1,2]>0).all()):
        raise ValueError('Accepted target absent in recorded frontier')
    return a.astype(np.float64)


def estimate(blocks,coverage_blend=.35,ranking_blend=.5):
    # Cap dominance of a long-answer family without up-weighting a short smoke test.
    weights=np.concatenate([np.full(len(b),min(1.0,2048./len(b))) for b in blocks])
    data=np.concatenate(blocks)
    cells=data[:,0].astype(int)
    label=data[:,1].astype(int)
    hit=label>=0
    side=(cells//4)%2
    proposed=np.bincount(cells,weights,minlength=56)
    hits=np.bincount(cells,weights*hit,minlength=56)
    prior=np.tile([.95]*4+[.72]*4,7)
    posterior=(hits+96*prior)/(proposed+96)
    coverage=prior + coverage_blend*(posterior-prior)
    # P(child|hit) = softmax((1+b0) * H9 pre-softmax logit + b1 * clipped edge residual).
    # Clipping the solver protects small branch classes and prevents overflow in inference.
    result=np.zeros(60,dtype='<f4')
    result[:56]=coverage
    diagnostic=dict(row_count=len(data),hits=int(hit.sum()),accepted=int(data[:,3].sum()),
                    by_cell_n=np.bincount(cells,minlength=56).tolist(),
                    by_cell_hit=np.bincount(cells[hit],minlength=56).tolist(),
                    expert_cache_changed=False,
                    effective_rows=float(weights.sum()),ranking=[])
    for which in range(2):
        sel=hit & (side==which)
        x=np.stack((data[sel,4:20],data[sel,20:36]),axis=2)
        y=label[sel]
        w=weights[sel]
        ii=np.arange(len(y))
        coef=np.zeros(2,dtype=float)
        def nll(beta):
            z=x[:,:,0]+np.einsum('ijk,k->ij',x,beta)
            z-=z.max(axis=1,keepdims=True)
            probs=np.exp(z)
            denom=probs.sum(axis=1)
            ce=float(np.sum(w*(np.log(denom)-z[ii,y]))/max(1.,w.sum()))
            return ce,probs/denom[:,None]
        if len(y):
            for _ in range(8):
                _,p=nll(coef)
                mu=np.einsum('ij,ijk->ik',p,x)
                delta=x-mu[:,None,:]
                grad=np.sum((mu-x[ii,y])*w[:,None],axis=0)+48.*coef
                hess=np.einsum('i,ij,ijk,ijl->kl',w,p,delta,delta)+48.*np.eye(2)
                step=np.linalg.solve(hess,grad)
                nxt=np.clip(coef-step,-.25,.25)
                if np.max(np.abs(coef-nxt))<1e-8: break
                coef=nxt
        coef*=ranking_blend
        result[56+2*which:58+2*which]=coef
        diagnostic['ranking'].append(dict(side=which,rows=len(y),beta=coef.tolist(),
             train_nll_baseline=nll(np.zeros(2))[0],train_nll_fit=nll(coef)[0]))
    def ce(c):
        return float(np.average(-np.log(np.where(hit,c[cells],1.-c[cells])),weights=weights))
    diagnostic.update(train_coverage_nll_baseline=ce(prior),train_coverage_nll_fit=ce(coverage),
                      coverage_by_cell=coverage.tolist(),coverage_blend=coverage_blend,
                      ranking_blend=ranking_blend)
    assert np.isfinite(result).all() and result.nbytes==240
    return result,diagnostic


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('-o','--output',required=True,type=Path)
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--coverage-blend',type=float,default=.35)
    parser.add_argument('--ranking-blend',type=float,default=.5)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if not (0<=args.coverage_blend<=1 and 0<=args.ranking_blend<=1):
        parser.error('Blend weights must be in [0,1]')
    arrays=[read(f) for f in args.inputs]
    table,report=estimate(arrays,args.coverage_blend,args.ranking_blend)
    report['tasks']=[dict(name=p.name,rows=len(a)) for p,a in zip(args.inputs,arrays)]
    report['checksum']=hashlib.sha256(table.tobytes()).hexdigest()
    report['deployment_digest']=report['checksum'][:16]
    tmp=args.output.with_suffix('.fit.tmp')
    tmp.write_bytes(table.tobytes())
    tmp.replace(args.output)
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
