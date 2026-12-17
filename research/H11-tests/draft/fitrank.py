"""CPU-only D3 tree replay. Learn a rank-8 selector update from competing K7 path masses.
Data partition is by task, internal tuning by blocked tail, never by held-out answers.
No token-level data written outside the caller's ephemeral H11 TRACE directory.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import hashlib,ctypes as C,csv,json,argparse,struct
D=Path(__file__).parent.resolve()
B=D.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance'
FIT=B/'tp2-H10-combo-1215/draft-prod/src/draft_fit.bin'
MODEL=Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-Dflash2/model.safetensors'
engine=C.CDLL(str(D/'replay.so'))
engine.replay.argtypes=[C.c_int]+[C.c_void_p]*8+[C.c_int]
def sh(x):return hashlib.sha256(x.tobytes()).hexdigest()[:16]
def weights():
    with MODEL.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; header=json.loads(f.read(n))
    def read(key):
        desc=header['candidate_selector.'+key]
        assert desc['dtype']=='BF16'
        bits=np.memmap(MODEL,dtype='<u2',mode='r',offset=8+n+desc['data_offsets'][0],shape=tuple(desc['shape']))
        value=np.empty_like(bits,dtype=np.float32,subok=False)
        for i in range(0,len(bits),2048):
            value[i:i+2048]=(bits[i:i+2048].astype('u4')<<16).view('f4').astype('f2').astype('f4')
        assert np.isfinite(value).all()
        return value
    return (read('hidden_projection.weight'),read('predecessor_codebook'),read('successor_codebook'))
def save(file,rows):
    with (D/file).open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
class Trace:
    def __init__(self,path):
        self.task=path.name.partition('-')[0]
        self.raw=np.memmap(path/'trace.raw',dtype='i4',mode='r').reshape(-1,2169)
        self.h=np.memmap(path/'hidden.f16',dtype='f2',mode='r').reshape(-1,7,2048).astype('f4')
        assert len(self.raw)==len(self.h)>=20 and np.isfinite(self.h).all()
        r=self.raw
        ids=r[:,:112].reshape(-1,7,16)
        n=r[:,-1]; out=r[:,2160:2168]
        assert ids.min()>=0 and ids.max()<248320 and n.min()>=1 and n.max()<=8
        assert np.isfinite(r[:,112:2016].view('f4')).all()
        assert np.array_equal(r[:,2153:2160],r[:,2016:2144].reshape(-1,8,16)[:,1:,10])
        starts=np.cumsum(n)-n
        stream=out[np.arange(8)[None,:]<n[:,None]]
        assert (r[1:,2152]==stream[starts[1:]-1]).all()
        assert (r[:,2152]>=0).all() and (r[:,2152]<248320).all()
        self.valid=starts+7<=len(stream)
        boundary=int(.75*len(r))
        self.training=self.valid&(np.arange(len(r))<boundary)&(starts+7<=starts[boundary])
        self.validation=self.valid&(np.arange(len(r))>=boundary)
        self.gold=np.pad(stream,(0,7),constant_values=-1)[starts[:,None]+np.arange(7)]
        self.orig=n-1
        self.delta=None
        self.baseline,self.errors,_=self.predict()
        diff=np.count_nonzero(self.valid & (self.baseline!=self.orig))
        print('checked',self.task,'windows',len(n),'fraction of exact trees',np.mean(self.errors==0),'accept length mismatched',diff,flush=True)
        if diff>max(1,.001*len(n)) or np.mean(self.errors==0)<.99:
            raise RuntimeError('baseline insufficiently reproduced')
    def predict(self,weight=None,train=0):
        r=self.raw
        grad=np.zeros((len(r),7,256),dtype='f4') if train else None
        delta=None if weight is None else np.ascontiguousarray(self.h @ (weight-W).T,dtype='f4')
        result=np.empty((len(r),3),dtype='i4')
        args=[r,self.gold,fit,P,S,delta,result,grad]
        assert all(x is None or x.flags.c_contiguous for x in args)
        rc=engine.replay(len(r),*[None if x is None else x.ctypes.data for x in args],train)
        assert not rc,rc
        return result[:,0],result[:,1],grad
    def gradient(self,mode):
        _,_,grad=self.predict(train=mode)
        # Repeated documents cannot dominate via answer length. The score derivative
        # of suffix substitution and threshold indicators is intentionally stopped.
        G=grad[self.training].reshape(-1,256).T @ self.h[self.training].reshape(-1,2048)
        return G/(np.linalg.norm(G.astype(np.float64))+1e-30)
    def score(self,w,group,method):
        pred=self.predict(w)[0] if w is not None else self.baseline
        mask={'train':self.training,'internal':self.validation,'heldout':self.valid}[group]
        a=pred[mask];b=self.baseline[mask];d=a-b
        return dict(task=self.task,split=group,method=method,windows=int(mask.sum()),
                    baseline=int(b.sum()),new=int(a.sum()),net=int(d.sum()),
                    wins=int((d>0).sum()),loss=int((d<0).sum()),recover=int(d[d>0].sum()),lost=int(-d[d<0].sum()),
                    pp=round(100.*d.mean()/7,6),delta_useful=round((d.mean()/(b.mean()+1))*100,6),
                    tree_mismatch=int((self.errors[mask]!=0).sum()),accept_mismatch=int((b!=self.orig[mask]).sum()))
def direction(train,mode):
    g=sum(t.gradient(mode) for t in train)/len(train)
    u,s,v=np.linalg.svd(g,full_matrices=False)
    m=(u[:,:8]*s[:8]) @ v[:8]
    return np.ascontiguousarray(m/np.linalg.norm(m.astype(np.float64)),dtype='f4')
def tracepath(path,key):
    options=[p.parent for p in path.glob('*/trace.raw') if p.parent.name.partition('-')[0]==key]
    if len(options)!=1:raise RuntimeError(('expected one TRACE record',key,len(options)))
    return options[0]
def main(a):
    assert a.trace.resolve().is_relative_to('/dev/shm') and a.trace.name.startswith('h11-')
    tasks=a.train.split(',');hold=a.test.split(',')
    assert not set(tasks)&set(hold)
    train=[Trace(tracepath(a.trace,k)) for k in tasks]
    allrows=[];selected={};outputs={}
    for method,mode in [('path',1),('local',2)]:
        vec=direction(train,mode)
        choices=[]
        for ratio in (.0005,.001,.002,.004,.008,.016,.032,.064):
            m=(W+vec*(np.linalg.norm(W)*ratio)).astype('f2').astype('f4')
            assert np.isfinite(m).all()
            vals=[]
            for t in train:
                row=t.score(m,'internal',method)
                row.update(relative_norm=ratio,digest=sh(m.astype('f2')))
                allrows.append(row)
                vals.append(row['delta_useful'])
            # Penalize regression in the weaker task, break ties towards smaller steps.
            merit=float(np.mean(vals)+min(vals)*.25)
            print(method,ratio,vals,round(merit,5),flush=True)
            choices.append((merit,-ratio,m))
        quality,neg,w=max(choices,key=lambda z:z[:2])
        selected[method]=dict(ratio=-neg,internal_metric=quality,sha=sh(w.astype('f2')))
        outputs[method]=w
    save('rank-search.csv',allrows)
    # Decide and commit the immutable candidate *before* opening test samples.
    candidate=max(selected,key=lambda k:selected[k]['internal_metric'])
    info=dict(original=sh(W.astype('f2')),train=tasks,holdout=hold,selected=selected,candidate=candidate)
    (D/'rank-lock.json').write_text(json.dumps(info,indent=2))
    w=outputs[candidate]
    w.astype('<f2').tofile(a.trace/'rank11.f16')
    print('locked',info,flush=True)
    tested=train+[Trace(tracepath(a.trace,k)) for k in hold]
    metrics=[]
    for t in tested:
        for method,w in outputs.items():
            for split in (['train','internal'] if t in train else ['heldout']):
                res=t.score(w,split,method)
                metrics.append(res);print(res,flush=True)
    save('rank-evaluation.csv',metrics)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('trace',type=Path)
    a.add_argument('--train',default='seo,scene');a.add_argument('--test',default='jsonedit,guide')
    a.add_argument('--validate-weights',action='store_true')
    a=a.parse_args()
    fit=np.fromfile(FIT,dtype='<f4')
    assert sh(fit)=='89dc8bfe0aef4b19'
    W,P,S=weights()
    assert W.shape==(256,2048) and P.shape==S.shape==(248320,256)
    print('base',sh(W.astype('f2')),'norms',*(float(np.linalg.norm(x)) for x in [W,P,S]),flush=True)
    if not a.validate_weights:main(a)

