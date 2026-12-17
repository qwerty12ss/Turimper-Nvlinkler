"""Diagnostic 4b. Skip transitions through two codebook products, strictly on the created path."""
from pathlib import Path
import os,sys,csv
F=Path(os.environ['F'])
exec(compile((F/'fit.py').read_text().split('data={}')[0],'fit.py','exec'))
from rank import weights
def table(k):return weights(slice(None),'candidate_selector.'+k)
A,B,H=map(table,['predecessor_codebook','successor_codebook','hidden_projection.weight'])
ab=np.load(F/'src/path.npy')
def assemble(d):
    l,y,features,cov,hit,twin=examples(d)
    l[:,:16]+=np.einsum('ijk,k->ij',features,ab[:16])+(cov@ab[16:])[:,None]
    valid=d.mask&(d.replay()[:,1]==0)
    tree=d.m['tree'][valid]
    ix,u=np.where(tree[:,:7,9]>=2)
    j=ix*7+u
    depth=tree[ix,u,9]
    prev=tree[ix,tree[ix,u,8],10]
    cand=d.cand[valid]
    main=cand[ix,depth-2,0]
    ids=cand[ix,depth]
    hh=d.m['hidden'][valid].astype('f')@H.T
    z=np.zeros((len(ix),16,8),'f')
    for start in range(0,len(ix),256):
        s=slice(start,start+256)
        mat=B[ids[s]]
        a=A[prev[s]];baseline=A[main[s]]
        for k in (0,1):
            h=hh[ix[s],depth[s]-k]
            raw=np.einsum('ij,ikj->ik',a*h,mat)
            delta=np.einsum('ij,ikj->ik',(a-baseline)*h,mat)
            b=(tree[ix[s],u[s],13]>0)[:,None]
            z[s,:,k*4:k*4+4]=np.stack([raw,delta,raw*b,delta*b],axis=2)
    z=np.clip(z*.25,-2,2)
    # Substituted lane 15 has no valid successor code for its former candidate.
    rec=do(d)[valid].reshape(-1,530)[j,:512].reshape(-1,16,32)
    z[rec[:,:,11]>0]=0
    return l[j],y[j],z,hit[j],twin[j]
data={}
for d in samples(['train','test','hold']):
    if d.name=='ledger':continue
    print('extract',d.name,flush=True)
    data[d.group,d.name]=assemble(d)
def prob(l,z,w):
    s=l.copy()
    s[:,:16]+=np.einsum('ijk,k->ij',z,w)
    a=np.exp(s-s.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True)
l,y,z,hit,twin=[np.concatenate(col)for col in zip(*[d for (g,k),d in data.items() if g=='train'])]
coef=np.zeros(8,'f')
for i in range(75):
    p=prob(l,z,coef)
    p[np.arange(len(y)),y]-=1
    p*=.3+.7*hit[:,None]
    g=np.einsum('ij,ijk->k',p[:,:16],z)/len(y)
    coef-=.8*(g+.001*coef)
print('frozen coefficients',coef)
with open(F/'data/skip.csv','w') as f:
    print('split,task,subset,variant,n,top1,nll',file=f)
    for (group,name),(l,y,z,hit,twin) in data.items():
        for label,w0 in [('base',coef*0),('skip',coef)]:
            p=prob(l,z,w0)
            for segment,m in [('all',hit|~hit),('onpath',hit),('twins',twin)]:
                print(group,name,segment,label,int(m.sum()),int((p[m,:16].argmax(1)==y[m]).sum()),-np.log(p[m,y[m]]).mean(),file=f,sep=',')
