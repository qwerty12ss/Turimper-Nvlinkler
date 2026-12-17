from pathlib import Path
import numpy as np,ctypes as C,sys,hashlib,csv,json
HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE.parent))
from screen import fit,LIB,Task
from freeze import labels,vector
POL={3:'W7EI',4:'W7',7:'W7I'}
def write_csv(name,rows):
    with open(HERE/name,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def digest(b):return hashlib.sha256(b).hexdigest()
solver=C.CDLL(str(HERE/'teacher.so'))
solver.oracle.argtypes=[C.c_int]+[C.c_void_p]*6;solver.oracle.restype=C.c_int
def settings(arm):
    return vector(*labels[POL[arm]])
def run(task,arm,theta=fit,oracle=False):
    opt=settings(arm)
    res=np.empty((task.n,3),np.int32)
    rows=np.full((task.n,7,40),np.nan,np.float32) if oracle else None
    data=[task.raw,task.gz,theta,opt,res,rows]
    assert all(v is None or v.flags.c_contiguous for v in data)
    assert theta.shape==(60,) and theta.dtype==np.float32 and np.isfinite(theta).all()
    assert ((theta[:56]>0)&(theta[:56]<=1)).all() and (abs(theta[56:])<=.5).all()
    rc=(solver.oracle if oracle else LIB.replay)(task.n,*[v.ctypes.data if v is not None else None for v in data])
    assert not rc
    return rows if oracle else res[:,0].copy()
def data_for(tasks,arm,summary):
    ys=[];ws=[]
    for d in tasks:
        p=run(d,arm)
        r=run(d,arm,oracle=True)
        a=r[d.train].reshape(-1,40)
        a=a[np.isfinite(a[:,0])].astype(np.float64)
        assert np.isfinite(a).all() and (a[:,0]>=0).all() and (a[:,0]<56).all()
        # Verify the coverage prefix can support every actually accepted token.
        supported=(r[:,:,1]>=0).sum(axis=1)
        assert (supported[d.train]>=p[d.train]).all()
        # Modest weighting by depth and task. Do not ignore low-probability branches.
        w=.65+.35*np.sqrt(np.maximum(0,a[:,2]))
        w*=min(1,1800/len(a))
        ws.append(w);ys.append(a)
        eligible=int((a[:,1]>=0).sum())
        summary.append(dict(policy=arm,task=d.name,n=int(d.train.sum()),observations=len(a),eligible=eligible,accepted=int(p[d.train].sum()),nonexpanded_supported=eligible-int(p[d.train].sum()),effective_weight=round(w.sum(),4)))
    return np.vstack(ys),np.concatenate(ws)
def estimate(data,w,arm):
    cells=data[:,0].astype(int)
    hit=data[:,1]>=0
    side=(cells//4)%2
    nr=np.bincount(cells,w,minlength=56)
    pos=np.bincount(cells,w*hit,minlength=56)
    base=fit.copy().astype('d')
    theta=base.copy()
    cov=(pos+64*base[:56])/(nr+64)
    cov[:8]=base[:8]
    theta[:56]=cov
    details=[]
    for branch in [0,1]:
        mask=hit&(side==branch)
        x=np.stack((data[mask,8:24],data[mask,24:40]),axis=2)
        y=data[mask,1].astype(int)
        a=w[mask]
        ids=np.arange(len(y))
        prior=base[56+2*branch:58+2*branch].copy()
        adjusted=prior.copy()
        adjusted[0]+=1.
        adjusted[1]+=settings(arm)[6+branch]
        lam=128.
        def evaluate(delta):
            beta=adjusted+delta
            z=x @ beta
            z-=z.max(axis=1,keepdims=True)
            probs=np.exp(z);den=probs.sum(1)
            ce=float(np.sum(a*(np.log(den)-z[ids,y]))/a.sum())
            return ce,probs/den[:,None]
        delta=np.zeros(2,dtype=float)
        for _ in range(10):
            _,p=evaluate(delta)
            mu=np.einsum('ic,icp->ip',p,x)
            center=x-mu[:,None,:]
            grad=((mu-x[ids,y])*a[:,None]).sum(0)+lam*delta
            H=np.einsum('i,ic,icp,icq->pq',a,p,center,center)+lam*np.eye(2)
            step=np.linalg.solve(H,grad)
            nxt=np.clip(delta-step,-.18,.18)
            if np.max(abs(nxt-delta))<1e-8: break
            delta=nxt
        theta[56+2*branch:58+2*branch]+=delta
        details.append(dict(arm=arm,branch=branch,count=len(y),temperature_shift=float(delta[0]),residual_shift=float(delta[1]),ce_old=evaluate(np.zeros(2))[0],ce_new=evaluate(delta)[0]))
    return theta,details
def side_index(j):
    if j in ('depth_all','depth_late','depth_soft','depth_hot','side','main'):
        x=np.arange(56)
        return x[((x>=8)&({'depth_all':x>=0,'depth_late':x>=32,'depth_soft':x%4<=1,'depth_hot':x%4>=2,'side':x%8>=4,'main':x%8<4}[j]))]
    if j.startswith('depth'):
        i=int(j[5:]);return np.arange(8*i,8*i+8)
    return np.array([dict(temp_main=56,res_main=57,temp_side=58,res_side=59)[j]])
def changes(j):
    return [-.08,-.04,.04,.08] if j.startswith(('temp_','res_')) else [-.10,-.05,.05,.10]
def metrics(task,baseline,pred,part='train'):
    m=getattr(task,part)
    a=baseline[m];b=pred[m];w=len(a);n=a.sum()+w
    blocks=np.array_split(b-a,8)
    block_delta=np.array([i.sum() for i in blocks])
    error=float(block_delta.std(ddof=1)*np.sqrt(8)*100/n)
    return dict(net=int((b-a).sum()),useful=100*float((b-a).sum())/n,stderr=error,positive=int((block_delta>0).sum()),negative=int((block_delta<0).sum()))
def score(tasks,base,preds,part='train'):
    a,b=[metrics(t,p,q,part) for t,p,q in zip(tasks,base,preds)]
    mean=.5*(a['useful']+b['useful'])
    worst=min(a['useful'],b['useful'])
    sigma=.5*np.hypot(a['stderr'],b['stderr'])
    return dict(seo=a['net'],scene=b['net'],mean=round(mean,5),worst=round(worst,5),block_noise=round(sigma,5),score=round(.7*mean+.3*worst-.25*sigma,5),positive=a['positive']+b['positive'],negative=a['negative']+b['negative'])
def interpolate(theta,arm):
    prior=fit.astype(float)
    for cov in (0.,.25,.5,1.):
        for rank in (0.,.35,.7,1.):
            for mask in ('full','temperature','residual','main','side'):
                if rank==0 and mask!='full':continue
                if cov==0 and rank==0:continue
                xx=np.array([cov]*56+[rank]*4)
                if mask=='temperature':xx[[57,59]]=0
                if mask=='residual':xx[[56,58]]=0
                if mask=='main':xx[[58,59]]=0
                if mask=='side':xx[[56,57]]=0
                yield dict(arm=arm,kind='rank' if rank else 'coverage',mask=mask,cov=cov,rank=rank),(prior+xx*(theta-prior)).astype('f4')
def tune():
    tasks=[Task(n) for n in ('seo','scene')]
    diagnostic=[];experiments=[];n_rows=[];coeff=[];chosen=[];pool={}
    for arm in POL:
        base=[run(t,arm) for t in tasks]
        a,w=data_for(tasks,arm,n_rows)
        theta,notes=estimate(a,w,arm);coeff+=notes
        for feat in ['depth_all','depth_late','depth_soft','depth_hot','side','main']+[f'depth{d}' for d in range(1,7)]+['temp_main','res_main','temp_side','res_side']:
            idx=side_index(feat)
            for delta in changes(feat):
                c=fit.copy()
                if idx[0]>=56:c[idx]+=delta
                else:c[idx]=np.minimum(1,c[idx]*(1+delta))
                pred=[run(d,arm,c) for d in tasks]
                e=score(tasks,base,pred,'train')
                v=score(tasks,base,pred,'inner')
                diagnostic.append(dict(arm=arm,feature=feat,step=delta,**e,check_seo=v['seo'],check_scene=v['scene'],check_mean=v['mean']))
        for desc,c in interpolate(theta,arm):
            pred=[run(d,arm,c) for d in tasks]
            e=score(tasks,base,pred,'train')
            v=score(tasks,base,pred,'inner')
            key=digest(c.tobytes())
            pool[key]=c
            experiments.append(dict(**desc,**e,check_seo=v['seo'],check_scene=v['scene'],check_mean=v['mean'],check_score=v['score'],sha256=key))
        for kind in ('coverage','rank'):
            options=[x for x in experiments if x['arm']==arm and x['kind']==kind and x['seo']>=0 and x['scene']>=0 and x['mean']>0 and x['negative']<=x['positive']]
            # Pick the best training candidate that does not lose either held-in task by >1
            # and does not lose any continuation token overall in inner validation.
            options.sort(key=lambda x:(-x['score'],x['cov']+x['rank'],x['sha256']))
            options=[x for x in options if min(x['check_seo'],x['check_scene'])>=-1 and x['check_seo']+x['check_scene']>=0]
            print(arm,kind,len(options),options[0] if options else None,flush=True)
            if options:
                x=options[0]
                chosen.append(dict(name=f'p{arm}_'+('cov' if kind=='coverage' else 'rank'),**x))
    write_csv('sensitivity.csv',diagnostic);write_csv('screen.csv',experiments)
    write_csv('observations.csv',n_rows);write_csv('fit-score.csv',coeff)
    if chosen:
        manifest=json.dumps(chosen,indent=2,sort_keys=True)
        f=HERE/'frozen.json'
        if f.exists():assert f.read_text()==manifest
        f.write_text(manifest)
        for x in chosen:(HERE/(x['name']+'.bin')).write_bytes(pool[x['sha256']].tobytes())
if __name__=='__main__':tune()
