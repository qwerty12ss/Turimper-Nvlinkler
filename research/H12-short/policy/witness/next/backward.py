from nextcpu import *
def logsum(x):
    m=x.max(-1,keepdims=True)
    return (m+np.log(np.exp(x-m).sum(-1,keepdims=True)))[:,:,:,0] if x.ndim==4 else (m+np.log(np.exp(x-m).sum(-1,keepdims=True)))[...,0]
def logs(x):
    return x-logsum(x)[...,None]
def center(x):
    return x-x.mean(-1,keepdims=True)
def features(d):
    u=d.raw[:,1904:2016].view(np.float32).reshape(-1,7,16)
    q=d.raw[:,112:1904].view(np.float32).reshape(-1,7,16,16)
    edge=.8*q[:,1:]+.2*u[:,1:,None,:]
    lo=logs(edge/1.45)
    p=np.exp(lo)
    unary=logs(u[:,1:]/1.45)
    marginal=np.exp(unary)
    e=q[:,1:]-u[:,1:,None,:]
    pooled=logsum(edge/1.45)
    sig={'lse':pooled,'mean':edge.mean(-1),'high':edge.max(-1),'peak':p.max(-1),'entropy':(lo*p).sum(-1),'margin':lo.max(-1)-np.partition(lo,-2,-1)[:,:,:,-2],
         'agreement':logsum(lo+unary[:,:,None,:]),'mode':np.take_along_axis(unary[:,:,None,:],lo.argmax(-1)[...,None],axis=-1)[:,:,:,0],
         'cross':(p*unary[:,:,None,:]).sum(-1),'reverse':(lo*marginal[:,:,None,:]).sum(-1),'kl':(p*(lo-unary[:,:,None,:])).sum(-1),
         'edge':(p*e).sum(-1),'mono':(marginal[:,:,None,:]*e).sum(-1),
         'best':e[:,:,:,0],'mode0':lo[:,:,:,0],'span':e.max(-1)-e.min(-1)}
    for g,weight in [('chain',.6),('full',1.)]:
        b=np.zeros((d.n,7,16),np.float32)
        for k in range(5,-1,-1):b[:,k]=center(logsum(edge[:,k]/1.45+weight*b[:,k+1,None,:]))
        sig[g]=b[:,:-1]
    result={}
    for name,z in sig.items():
        b=np.zeros_like(u,order='C');b[:,:-1]=np.clip(center(z),-4,4)
        assert np.isfinite(b).all()
        result[name]=b
    return result
def train():
    data=[Task(k) for k in ('seo','scene')]
    feat=[features(d) for d in data]
    rows=[]
    for arm in (40,24):
        ref=policy(arm);baseline=[predict(d,ref) for d in data]
        for name in feat[0]:
            for strength in (-.6,-.3,-.15,-.08,.08,.15,.3,.6):
                v=ref.copy();v[72]=strength
                trial=[predict(d,v,z[name]) for d,z in zip(data,feat)]
                rows.append(dict(arm=arm,**evaluate(data,baseline,trial,f'{name}_{strength}')))
        save('witness/next/backward.csv',rows)
        a=[x for x in rows if x['arm']==arm]
        for x in sorted(a,key=lambda y:-(y['train_mean']+y['train_min']))[:6]:print(*x.values())
if __name__=='__main__':train()
