"""One real DFlash2 dense projection. Train a master copy on a single CPU core."""
import sys,os,csv,time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,weights,np
import torch as t
t.set_num_threads(1)
tmp=Path(Path('root').read_text().strip())
assert tmp.name.startswith('d2cost.') and tmp.parent==Path('/dev/shm')
def tensor(name):
    key='candidate_selector.'+name
    return t.from_numpy(weights(slice(None),key))
p0=tensor('hidden_projection.weight')
pr=tensor('predecessor_codebook')
su=tensor('successor_codebook')
rows=[]
def fit(d,mode='ce'):
    i,j=np.where(d.mask[:,None] & (np.arange(7)[None,:]<=d.accept[:,None]))
    gold=d.gold[i,j]
    ids=d.cand[i,j]
    top=(ids==gold[:,None]).any(axis=1)
    pos=(ids==gold[:,None]).argmax(axis=1)
    parent=np.where(j>0,d.gold[i,np.maximum(0,j-1)],d.m['ids'][i,0])
    parents=d.cand[i,np.maximum(0,j-1)]==parent[:,None]
    avail=top & ((j==0)|parents.any(1))
    H=d.m['hidden'][i,j]
    U=d.m['unary'][i,j]
    p=p0.clone()
    adam=[t.zeros_like(p) for _ in range(2)]
    m,v=adam
    steps=0;elapsed=[];pack=[]
    n=int(d.mask.sum())
    hist=np.lib.format.open_memmap(tmp/f'{d.name}-{mode}-projection.npy' if mode!='ce' else tmp/f'{d.name}-projection.npy',mode='w+',dtype='f',shape=((n+31)//32,256,2048))
    def to(x):return t.from_numpy(x[sl][avail[sl]])
    for first in range(0,n,32):
        sl=slice(*np.searchsorted(i,[first,first+32]))
        hist[first//32]=p.numpy()
        start=time.perf_counter_ns()
        h=to(H).float()
        if len(h):
            o=pr[to(parent)][:,None,:]*su[to(ids)]
            logits=to(U)+t.bmm(o,(h@p.T).unsqueeze(-1)).squeeze(-1)
            y=to(pos)
            q=logits.softmax(-1)
            if mode=='eal':
                wi,wj=i[sl][avail[sl]]-first,j[sl][avail[sl]]
                probs=t.zeros(32,7)
                probs[wi,wj]=q[t.arange(len(y)),y]
                lengths=probs.cumprod(-1)
                coeff=lengths.flip(-1).cumsum(-1).flip(-1)[wi,wj]
            q[t.arange(len(y)),y]-=1
            if mode=='eal':q*=coeff[:,None]
            g=(t.bmm(q.unsqueeze(1),o).squeeze(1).T@h)/len(h)
            steps+=1
            m.lerp_(g,.1);v.mul_(.99).addcmul_(g,g,value=.01)
            p.addcdiv_(m,v.sqrt().add_(1e-8),value=-.00004*(1-.99**steps)**.5/(1-.9**steps))
        wire=p.half()
        end=time.perf_counter_ns()
        assert t.isfinite(wire).all()
        if first and first+32<=n:elapsed.append((end-start)/1000);pack.append(len(h))
    hist.flush()
    rec=dict(group=d.group,name=d.name,rows=len(i),used=avail.sum(),steps=steps,mean_rows=round(float(np.mean(pack)),2),median_us=round(float(np.median(elapsed)),3),p95_us=round(float(np.percentile(elapsed,95)),3),max_us=max(elapsed),final_rms=(p-p0).std().item())
    print(*rec.values(),flush=True)
    rows.append(rec)
mode=os.environ.get('LOSS','ce')
assert mode in ['ce','eal']
for d in samples(['test','hold','train']):
    if d.name!='ledger':fit(d,mode)
with open('data/direct-cpu.csv' if mode=='ce' else 'data/eal-cpu.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
