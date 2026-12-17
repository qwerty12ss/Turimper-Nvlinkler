"""Chronological, single-thread host experiment. No access to CUDA."""
import os,sys,time,json,csv,math
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,weights,np
D=Path(__file__).parent
tmp=Path((D/'root').read_text().strip())
assert tmp.name.startswith('d2cost.') and tmp.parent==Path('/dev/shm')
def save(name,rows):
    with open(D/'data'/name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def norm(z):
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)
def nll(z,y):
    return -np.log(np.maximum(1e-18,norm(z)[np.arange(len(y)),y]))
class Adapter:
    def __init__(self,width,r):
        self.r=r;self.t=0
        self.A=np.random.default_rng(411).standard_normal((2048,r),dtype=np.float32)/np.float32(math.sqrt(2048))
        self.B=np.zeros((r,width),'f')
        self.m=[np.zeros_like(x) for x in (self.A,self.B)]
        self.v=[np.zeros_like(x) for x in (self.A,self.B)]
    def forward(self,h):
        self.x=h*np.float32(1/(3*math.sqrt(self.r)))
        self.z=self.x@self.A
        return self.z@self.B
    def learn(self,grad):
        self.t+=1
        g=(self.x.T@(grad@self.B.T),self.z.T@grad)
        for i,(w,lr) in enumerate([(self.A,.0001),(self.B,.003)]):
            m,v=self.m[i],self.v[i]
            m*=.9;m+=.1*g[i]
            v*=.99;v+=.01*g[i]**2
            w-=np.float32(lr*math.sqrt(1-.99**self.t)/(1-.9**self.t))*m/(np.sqrt(v)+1e-8)
def perc(v,n):return round(float(np.percentile(v,n)),3)
def run(d,r,edge=False):
    a=Adapter(256 if edge else 2048,r)
    # No training data after a speculative stop, no more than 7 useful predictions.
    i,j=np.where(d.mask[:,None] & (np.arange(7)[None,:]<=d.accept[:,None]))
    gold=d.gold[i,j]
    ids=d.cand[i,j]
    top=(ids==gold[:,None]).any(axis=1)
    ok=d.present[i,j]
    pos=(ids==gold[:,None]).argmax(axis=1)
    parent=np.where(j>0,d.gold[i,np.maximum(0,j-1)],d.m['ids'][i,0])
    parents=d.cand[i,np.maximum(0,j-1)]==parent[:,None]
    col=np.where(j==0,0,parents.argmax(axis=1))
    avail=top & ((j==0)|parents.any(1))
    if edge:ok=avail
    base=d.m['scores'][i,j,col] if edge else d.m['unary'][i,j]
    H=d.m['hidden'][i,j]
    assert H.shape==(len(i),2048)
    delta=np.zeros((len(i),a.B.shape[1]),'f2')
    new=np.empty_like(base)
    times=[];l1=[];l2=[];snap=[]
    for first in range(0,d.n,32):
        sl=slice(*np.searchsorted(i,[first,first+32]))
        if len(i[sl])==0:continue
        if os.getenv('SNAP'):
            snap.append((a.A/np.float32(3*math.sqrt(r)),a.B.copy()))
        start=time.perf_counter_ns()
        h=H[sl].astype('f')
        correction=a.forward(h)
        valid=ok[sl]
        if edge:
            W=prev[parent[sl],None]*succ[ids[sl]]
            logits=base[sl]+np.einsum('ijk,ik->ij',W,correction)
            y=pos[sl]
        else:
            labels=np.column_stack([ids[sl],gold[sl]])
            y=np.where(top[sl],pos[sl],16)
            W=head[labels]
            logits=np.einsum('ijk,ik->ij',W,h+correction)
            logits[top[sl],-1]=-1000.
        p=norm(logits)
        p[np.arange(len(y)),y]-=1
        p[~valid]=0
        grad=np.einsum('ij,ijk->ik',p,W)/np.float32(max(1,valid.sum()))
        if valid.any():a.learn(grad)
        elapsed=(time.perf_counter_ns()-start)/1000
        if first and first+32<=d.n:times.append(elapsed)
        delta[sl]=correction
        new[sl]=logits[:,:16]
        if edge:
            l1.extend(nll(base[sl],y)[valid]);l2.extend(nll(logits,y)[valid])
    if os.getenv('SNAP'):
        tag='edge' if edge else 'head'
        np.savez(tmp/f'{d.name}-{tag}{r}.npz',A=np.stack([x[0] for x in snap]).astype('f2'),B=np.stack([x[1] for x in snap]).astype('f2'))
    if not edge:
        np.save(tmp/(d.name+'-delta'+str(r)+'.npy'),delta)
        if r==8:
            loc=tmp/d.name
            loc.mkdir(exist_ok=True)
            for k,x in dict(h=H,i=i,j=j,gold=gold,top=top,present=ok,base=ids,stop=(j==d.accept[i])).items():np.save(loc/(k+'.npy'),x)
            for rank in [0,1]:
                z=np.load(d.path/f'r{rank}.npz')
                fixed=np.delete(z['initial'],z['slots'])+rank*124160
                np.save(loc/f'fixed{rank}.npy',fixed)
                np.save(loc/f'swap{rank}.npy',z['swap']+rank*124160)
    assert np.isfinite(delta).all()
    b=(pos==base.argmax(1))&top&ok;c=(pos==new.argmax(1))&top&ok
    ret=dict(group=d.group,name=d.name,kind='edge' if edge else 'head',r=r,rows=len(i),used=int(ok.sum()),packets=a.t,
             p50_us=perc(times,50),p95_us=perc(times,95),mean_us=round(float(np.mean(times)),3),
             delta_rms=round(float(np.std(delta.astype('f'))),6),
             base1=int(b.sum()) if edge else '',new1=int(c.sum()) if edge else '',
             wins=int((c&~b).sum()) if edge else '',losses=int((b&~c).sum()) if edge else '',
             nll_old=float(np.mean(l1)) if edge else '',nll_new=float(np.mean(l2)) if edge else '')
    print(d.name,ret['kind'],r,ret['p50_us'],ret['delta_rms'],int(c.sum())-int(b.sum()) if edge else '',flush=True)
    return ret
def load(name):
    k='candidate_selector.'+name+'_codebook' if name else 'lm_head.weight'
    out=np.empty((248320,256 if name else 2048),dtype='f')
    for b in range(0,len(out),4096):out[b:b+4096]=weights(slice(b,b+4096),k)
    return out
head=load('')
prev=load('predecessor')
succ=load('successor')
out=[]
for d in samples(['test','hold','train']):
    if d.name=='ledger':continue
    for r in (8,32):
        for edge in (False,True):out.append(run(d,r,edge))
    save('second.csv' if os.getenv('SNAP') else 'cpu.csv',out)
print('complete',flush=True)
