"""Optional fitting of the static adapter from precomputed branch features.
Only the request-private correction in gpu.inc learns during inference.
"""
import numpy as np

def arrays(ex,feat):
    x=ex[:,:512].reshape(-1,16,32).copy()
    if not feat:x[:,:,28:]=0
    base=np.c_[ex[:,512:528],ex[:,529]]
    y=ex[:,528].astype(int)
    return x,base,y
def train(ex,importance,feat):
    x,base,y=arrays(ex,feat)
    rng=np.random.default_rng(198)
    w=(rng.standard_normal(545)*.1).astype('f')
    w[528:]=0
    m=np.zeros_like(w);v=m.copy()
    step=0
    for epoch in range(10):
        order=rng.permutation(len(y))
        for a in range(0,len(order),512):
            j=order[a:a+512]
            z=x[j].reshape(-1,32)
            mat=w[:512].reshape(32,16)
            out=w[528:544]
            h=np.maximum(z@mat+w[512:528],0)
            logits=base[j]
            logits[:,:16]+=(h@out+w[544]).reshape(-1,16)
            prob=np.exp(logits-logits.max(1,keepdims=True))
            prob/=prob.sum(1,keepdims=True)
            prob[np.arange(len(j)),y[j]]-=1
            g=(prob[:,:16]*(importance[j,None]/len(j))).ravel()
            adj=(g[:,None]*out)*(h>0)
            dw=np.concatenate([(z.T@adj).ravel(),adj.sum(0),h.T@g,g.sum(keepdims=True)])
            step+=1
            m=m*.9+dw*.1;v=v*.99+.01*dw*dw
            w-=.005*(m/(1-.9**step))/(np.sqrt(v/(1-.99**step))+1.e-7)
        if epoch in (2,9):yield (epoch+1,w.copy())

def fit(ex,onpath):
    if ex.ndim!=2 or ex.shape[1]!=530 or len(ex)!=len(onpath):
        raise ValueError('Expected 530 values per candidate group')
    if not np.isfinite(ex).all() or not np.isin(onpath,[0,1]).all():
        raise ValueError('Invalid records')
    return next(train(ex,.3+.7*onpath.astype('f'),False))[1]
