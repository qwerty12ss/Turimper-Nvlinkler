"""Associate equal-order collectives on the two ranks with a common monotonic clock."""
from pathlib import Path
import numpy as np,csv,os,collections
w=Path(__file__).resolve().parents[1]
raw=w/'private/events'
def get(f):
 h=f.read_text().splitlines();zero=int(h[0].split('cupti_start_ns=')[1].split()[0])
 names={int(r['id']):r['kernel'] for r in csv.DictReader(h[1:],delimiter='\t')}
 a=np.loadtxt(f.with_suffix('.events'),dtype='i8')
 a=a[np.argsort(a[:,1],kind='stable')]
 def events(name):return a[np.isin(a[:,0],[k for k,v in names.items() if name in v])]
 b=events('sm75tree5build')[1:,2]
 p=events('_prepare_dflash_inputs_kernel')[:,1]
 # b already skips the initial build. Exactly one boundary per complete interval.
 p=p[(p>b[0])&(p<b[-1])]
 assert len(p)==len(b)-1 and np.all((b[:-1]<p)&(p<b[1:])),f
 push=events('ipc_tp2_remote_push_kernel')
 h=f.name.split('-tp')
 dt1,off1,dt2,off2=map(int,(raw/(h[0]+'-tp'+h[1][0]+'.clk')).read_text().split())
 offset=(off1+off2)//2-zero
 out={}
 for i,(l,r) in enumerate(zip(b,b[1:])):
    v=push[(push[:,1]>=l)&(push[:,1]<r)]
    for j,(idx,u,z) in enumerate(v):out[i,j]=('verify' if u<p[i] else 'draft',int(u)-offset,int(z)-offset)
 return len(b)-1,out
def write(name,rows):
 if rows:
    with (w/'data'/name).open('w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
rows=[];agg=[]
for f in sorted(raw.glob('*-tp0-*.tsv')):
 tag=f.name.split('-tp')[0]
 a,x=get(f);b,y=get(next(raw.glob(tag+'-tp1-*.tsv')))
 assert a==b and x.keys()==y.keys()
 by=collections.defaultdict(list)
 for (i,j),(label,u,v) in x.items():
    label2,t,z=y[i,j]
    assert label==label2
    r=dict(tag=tag,phase=label,window=i,index=j,rank0_us=(v-u)/1000,rank1_us=(z-t)/1000,skew_us=abs(t-u)/1000,late_to_end_us=(max(v,z)-max(u,t))/1000,span_us=(max(v,z)-min(u,t))/1000)
    rows.append(r);by[label].append(r)
 for label,part in by.items():
    agg.append(dict(tag=tag,phase=label,windows=a,calls_per_window=len(part)/a,**{k:round(sum(r[k] for r in part)/a,3) for k in ('rank0_us','rank1_us','skew_us','late_to_end_us','span_us')}))
write('push-details.csv',rows)
write('push.csv',agg)
