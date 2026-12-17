"""Fit frozen residual models. Never write to H17. Hold projects do not participate in scaling/fit."""
import sys,os
from pathlib import Path
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,arrays,do,np
F=Path(os.environ['F'])
w=np.load(F/'src/all_0_3.npy')
def examples(d):
    valid=d.mask&(d.replay()[:,1]==0)
    ex=do(d)[valid].reshape(-1,530)
    f,l,y=arrays(ex,False)
    l[:,:16]+=np.maximum(0,f@w[:512].reshape(32,16)+w[512:528])@w[528:544]+w[544]
    tr=d.m['tree'][valid]
    tp=tr[:,:7].reshape(-1,16)
    ix=np.arange(len(tp))//7
    path=d.m['path'][valid]
    hit=((path[:,:,None]==np.arange(7))&(np.arange(8)[None,:,None]<=d.accept[valid,None,None])).any(1).ravel()
    dep=tp[:,9]
    parents=tr[ix,tp[:,8].clip(0)]
    gp=tr[ix,parents[:,8].clip(0)]
    ids=d.cand[valid][ix,dep]
    ins=f[:,:,11]>0
    age=np.zeros(len(tp),'i')
    for j in range(1,7):
        a=tr[ix,tp[:,j].clip(0,7),13]
        age=np.where((j<=dep)&(a>0),dep-j+1,age)
    u=dep[:,None]
    p=(parents[:,10,None]==ids)&(u>=2)&~ins
    g=(gp[:,10,None]==ids)&(u>=3)&~ins
    different=(u>=2)&(parents[:,11,None]!=0)
    b=f[:,:,14]
    r=f[:,:,6]
    v=f[:,:,7]
    h=f[:,:,1]
    s=f[:,:,10]
    # Conditional score difference of the current row vs the row of column zero.
    sc=d.m['scores'][valid][ix,dep]
    col=np.where((dep>0)&(f[:,0,17]==0),tp[:,11],0)
    delta=np.clip(.3*(sc[np.arange(len(tp)),col]-sc[:,0,:]),-3,3)*(~ins)
    a=np.minimum(age[:,None],3)/3.
    features=np.stack([p,g,p*b,g*b,r*different,v*different,s*different,h*different,
                       delta,delta*a,r*a,v*a,h*a,s*a,r*p,r*g],axis=-1).astype('f')
    c=f[:,0,:]
    cov=np.stack([np.ones(len(c)),c[:,2],c[:,3],c[:,4],c[:,8],c[:,9],c[:,12],c[:,13],c[:,14],c[:,15],
                  c[:,16],c[:,17],c[:,25],a[:,0],different[:,0],c[:,2]*c[:,14]],axis=1).astype('f')
    twin=np.zeros((len(tr),7),bool)
    for i in range(1,7):
        for j in range(1,i):
            mask=(tr[:,i,9]==tr[:,j,9])&(tr[:,i,8]!=tr[:,j,8])&(tr[:,i,10]==tr[:,j,10])
            twin[mask,i]=twin[mask,j]=True
    return l,y,features,cov,hit,twin.ravel()
def pred(l,x,c,w):
    out=l.copy()
    out[:,:16]+=np.einsum('ijk,k->ij',x,w[:16])+(c@w[16:])[:,None]
    p=np.exp(out-out.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)
def train(z,arm):
    l,y,x,c,h,_=z
    w=np.zeros(32,'f');m=w.copy();v=w.copy()
    idx=np.arange(len(y))
    # Path model fitted on conditional distribution with outside mass held out.
    if arm==4:
        l=l.copy();l[:,16]=-100.
    for t in range(1,121):
        p=pred(l,x,c,w)
        p[idx,y]-=1
        p*=((.3+.7*h)*(y<16 if arm==4 else 1))[:,None]
        g=(np.r_[np.einsum('ij,ijk->k',p[:,:16],x),np.zeros(16)] if arm==4 else np.r_[np.zeros(16),-p[:,16]@c])/len(y)+.0004*w
        m=.9*m+.1*g;v=.99*v+.01*g*g
        w-=.04*m/(1-.9**t)/(np.sqrt(v/(1-.99**t))+1e-8)
    return w
data={}
for d in samples(['train','test','hold']):
    if d.name=='ledger':continue
    print('loaded',d.group,d.name,flush=True)
    data[d.group,d.name]=examples(d)
trainset=[np.concatenate(col)for col in zip(*[d for (g,k),d in data.items() if g=='train'])]
w4=train(trainset,4);w6=train(trainset,6)
assert np.isfinite(w4+w6).all()
np.save(F/'src/path.npy',(w4+w6).astype('f'))
print('weights',w4+w6)
with (F/'data/residual.csv').open('w') as f:
    print('group,task,mode,subset,rows,top1,nll,brier',file=f)
    for (g,k),(l,y,x,c,h,t) in data.items():
        for arm,w0 in [('base',w4*0),('path',w4),('coverage',w6),('joint',w4+w6)]:
            p=pred(l,x,c,w0)
            for name,mask in [('all',h|~h),('onpath',h),('twins',t)]:
                print(g,k,arm,name,mask.sum(),(p[mask,:16].argmax(1)==y[mask]).sum(),-np.log(p[mask,y[mask]]).mean(),((p[mask,16]-(y[mask]==16))**2).mean(),file=f,sep=',')
