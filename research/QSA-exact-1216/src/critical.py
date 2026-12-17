from pathlib import Path
import numpy as np,csv,sys
raw=Path('private/events') if Path('private/events').is_dir() else Path(Path('root').read_text().strip())
def matrix(f):
 keys={int(x['id']):x['kernel'] for x in csv.DictReader(f.read_text().splitlines()[1:],delimiter='\t')}
 e=np.loadtxt(f.with_suffix('.events'),dtype='i8')
 e=e[np.argsort(e[:,1],kind='stable')]
 ids=np.array([i for i,n in keys.items() if 'sm75tree5build' in n])
 b=e[np.isin(e[:,0],ids),1][1:]
 segments=[e[(e[:,1]>=a)&(e[:,1]<c)] for a,c in zip(b,b[1:])]
 ns=[];stats=[]
 for a,t in zip(b,segments):
  ix=[j for j,(k,*_) in enumerate(t) if any(s in keys[k] for s in ('nccl','score19','_prepare_dflash_inputs_kernel','sm75tree5build'))]
  names=[keys[t[i,0]][:20] for i in ix]
  if ns:assert ns==names
  ns=names
  cur=t[ix,1:]-a
  stats.append(np.stack([cur[:,0],cur[:,1]-cur[:,0],np.r_[0,cur[1:,0]-cur[:-1,1]]],axis=1)/1e3)
 return ns,np.array(stats)
if __name__=='__main__':
 k=sys.argv[1];r=sys.argv[2];tag=sys.argv[3] if len(sys.argv)>3 else 'trace'
 files=sorted(raw.glob(f'{tag}a{k}-*-fox-18-tp{r}-*.tsv'))
 xs=[]
 for f in files:
  ns,a=matrix(f);xs.append(a)
 a,b=[np.concatenate([xs[i] for i in index]) for index in [(0,3),(1,2)]]
 def diff(x,y):return np.mean(y,axis=0)-np.mean(x,axis=0)
 d=diff(a,b)
 for i,(p,t,gap) in enumerate(d):
  if i%10==0 or abs(t)>6 or abs(gap)>7 or '_prepare_' in ns[i]:
   print(i,ns[i][:11],*(round(v,1) for v in (p,t,gap,*a[:,i,1:].mean(0),*b[:,i,1:].mean(0))))
