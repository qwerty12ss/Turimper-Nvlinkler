"""Compare aligned, full, raw FP16 logits for an identical history. No network, no CUDA."""
import argparse, sys, json
from pathlib import Path
import numpy as np
V=248320
def compare(ref,other,dim=V):
    if ref.ndim!=2 or ref.shape[1]!=dim or ref.shape!=other.shape or not len(ref):
        raise ValueError('Нужны одинаковые непустые матрицы позиций на весь словарь.')
    if ref.dtype!=np.dtype('<f2') or other.dtype!=ref.dtype:raise ValueError('Входные логиты должны быть FP16.')
    kl=[];changed=wrong=ndiff=0;worst=0.;margins=[];first=None
    for start in range(0,len(ref),4):
        a,b=[x[start:start+4] for x in (ref,other)]
        mask=(a.view('<u2')!=b.view('<u2'))
        ndiff+=int(mask.sum())
        row=mask.any(axis=1)
        if first is None and np.any(row):first=start+int(np.flatnonzero(row)[0])
        changed+=int(row.sum())
        a,b=a.astype('d'),b.astype('d')
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError('NaN/Inf. Сравнивать до маскирования, только допустимые токены.')
        wrong+=int((a.argmax(1)!=b.argmax(1)).sum())
        largest=np.partition(a,-2,axis=1)[:,-2:]
        margins.extend((largest[:,1]-largest[:,0]).tolist())
        worst=max(worst,float(abs(a-b).max()))
        for y in (a,b):
            y-=y.max(1,keepdims=True)
            y-=np.log(np.exp(y).sum(1,keepdims=True))
        kl.extend((np.exp(a)*(a-b)).sum(1).tolist())
    return dict(positions=len(ref),vocab=dim,changed_elements=ndiff,changed_positions=changed,
                first_zero_based=first,top1_mismatch=wrong,mean_kl_nat=float(np.mean(kl)),max_kl_nat=float(max(kl)),
                p99_kl_nat=float(np.percentile(kl,99)),max_abs_logit=worst,min_top2_margin=float(min(margins)))
def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--self-test',action='store_true')
    arg.add_argument('paths',nargs='*')
    args=arg.parse_args()
    if args.self_test:
        a=np.array([[1,1,-1,0],[1,2,-1,3]],'<f2')
        assert compare(a,a,4)['mean_kl_nat']==0
        b=a.copy();b[0,3]=-0.;b[1,2]=5.
        r=compare(a,b,4)
        assert r['changed_elements']==2 and r['top1_mismatch']==1 and r['first_zero_based']==0 and r['mean_kl_nat']>0
        b[0,0]=np.nan
        try:compare(a,b,4)
        except ValueError:pass
        else:raise AssertionError
        print('OK')
        return 0
    if len(args.paths)!=2:arg.error('Укажите reference.npy candidate.npy')
    r=compare(*(np.load(Path(p),mmap_mode='r',allow_pickle=False) for p in args.paths))
    print(json.dumps(r,indent=2,allow_nan=False))
    return int(r['changed_elements']>0)
if __name__=='__main__':sys.exit(main())
