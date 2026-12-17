"""Independent frozen-anchor checks. Read only the traces after the selection lock."""
import fitrank as F
import os,json,sys,hashlib
import numpy as np
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
def score(raw,h,w):
    ids=raw[:,:112].reshape(-1,7,16)
    pred=np.empty_like(ids)
    pred[:,0,:]=raw[:,2152,None]
    pred[:,1:,:]=ids[:,:-1,:]
    u=raw[:,1904:2016].view(np.float32).reshape(-1,7,16)
    active=(h@w.T).astype('f2').astype('f4')
    p=(F.P[pred]*active[:,:,None,:]).astype('f2').astype('f4')
    s=F.S[ids]
    return u[:,:,None,:]+sum(p[:,:,:,r:r+128]@s[:,:,:,r:r+128].swapaxes(-2,-1) for r in (0,128))
def main(path):
    lock=json.loads((F.D/'rank-lock.json').read_text())
    model=path/'rank11.f16'
    assert model.stat().st_size==1048576
    m=np.fromfile(model,dtype='<f2').reshape((256,2048))
    assert np.isfinite(m).all() and F.sh(m)==lock['selected'][lock['candidate']]['sha']
    F.W,F.P,F.S=F.weights()
    F.fit=np.fromfile(F.FIT,'<f4')
    assert F.sh(F.W.astype('f2'))==lock['original']
    w=m.astype('f4')
    delta=w-F.W
    ratio=float(np.linalg.norm(delta.astype('f8'))/np.linalg.norm(F.W.astype('f8')))
    assert 0<ratio<.2
    print('sha256',hashlib.sha256(m.tobytes()).hexdigest(),'ratio',ratio,'modified FP16 weights',np.count_nonzero(delta),flush=True)
    records=[]
    for name in lock['holdout']+lock['train']:
        tpath=F.tracepath(path,name)
        task=F.Trace(tpath)
        key=tpath.name.partition('TRACE_')[2]
        family,mode=key.split('_')
        tag='A2' if mode=='audit3' else 'TRACE'
        d=F.B/'tp2-H11-tests-lab-1216/results'/tag/family/mode
        saved=(d/(name+'.hashes')).read_bytes()
        n=len(saved)//16
        seq=task.raw[:,2160:2168][np.arange(8)[None,:]<task.raw[:,-1][:,None]]
        hids=lambda ids:b''.join(hashlib.sha256(str(int(i)).encode()).digest()[:16] for i in ids)
        assert hids([task.raw[0,2152]])==saved[:16]
        assert n-1<=len(seq)<=n+8 and hids(seq[:n-1])==saved[16:]
        metrics=task.predict(w)[0]
        r=task.raw.copy()
        deltaabs=[]
        for i in range(0,len(r),32):
            a=slice(i,i+32)
            scores=r[a,112:1904].view(np.float32).reshape(-1,7,16,16)
            base=score(r[a],task.h[a],F.W)
            alt=score(r[a],task.h[a],w)
            deltaabs.append(np.abs(base-scores).reshape(-1))
            scores+=alt-base
        task.raw=r
        p=task.predict()[0]
        count=task.valid
        truth=task.orig
        err=np.concatenate(deltaabs)
        info=dict(task=name,dataset='holdout' if name in lock['holdout'] else 'train+validation',real_windows=len(r),
                  verified_ids=n,unpadded_windows=int(count.sum()),mean_score_diff=float(np.mean(err)),
                  p99_score_diff=float(np.quantile(err,.99)),orig_accepted=int(truth[count].sum()),
                  delta_linear=int((metrics[count]-truth[count]).sum()),delta_with_rounding=int((p[count]-truth[count]).sum()),
                  wins=int((p[count]>truth[count]).sum()),loss=int((p[count]<truth[count]).sum()))
        records.append(info)
        print(info,flush=True)
    F.save('rank-rounding.csv',records)
if __name__=='__main__':main(Path(sys.argv[1]))

