import os,csv,statistics as st
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parents[1]
os.chdir(W/'data')
def save(f,rows):
 with open(f,'w') as w:
    c=csv.DictWriter(w,fieldnames=rows[0].keys(),lineterminator='\n');c.writeheader();c.writerows(rows)
def read(f):return list(csv.DictReader(open(f)))
def group(key):
 for label,pat in [('P12','QKVZ QSA_projection Out lm_head lm_reorder'),('HC_pair','HC_down HC_up'),('GDN_pair','commit GDN_verify'),('QSA_logits','score'),('expert','W13 W2'),('route+cache','route expert_cache outer_moe'),('SHM','SHM'),('draft','draft'),('HC_norm','HC_norm')]:
    if key in pat.split():return label
 if key.startswith('gap'):return 'gap'
 return 'rest'
data=defaultdict(Counter)
for r in read('exclusive.csv'):
 tag=r['tag'].split('-')[0]
 k=r['category']
 d=data[tag]
 if k=='all':
    d['period']+=float(r['period_us'])/2
    d['n']=int(r['n'])
    continue
 if k=='W13+W2':continue
 d[group(k)]+=float(r['exclusive_us'])/2
 g=group(k)
 if g in ('P12','HC_pair','GDN_pair','QSA_logits','expert','route+cache'):
    d['busy_'+g]+=float(r['union_us'])/2
 d['excl']+=float(r['exclusive_us'])/2
out=[]
for tag,d in sorted(data.items()):
 d['overlap']=d['period']-d['excl']
 d['four_busy']=sum(d['busy_'+g] for g in ('P12','HC_pair','GDN_pair','QSA_logits'))
 d['four_excl']=sum(d[g] for g in ('P12','HC_pair','GDN_pair','QSA_logits'))
 print(tag,*[round(d[x]) for x in ('period','P12','HC_pair','GDN_pair','QSA_logits','four_busy','four_excl','expert','SHM','draft','gap','overlap')])
 out.append(dict(tag=tag,**{k:round(v,3) for k,v in sorted(d.items())}))
save('groups.csv',out)
raw=W/'private/events'
if not raw.is_dir():raw=Path((W/'root').read_text().strip())
rows=[];agg=[]
for f in sorted(raw.glob('trace*-000-fox-18-tp*-*.tsv')):
 tag=f.name.split('-')[0];rank=int(f.name.split('-tp')[1][0])
 table={int(r['id']):r['kernel'] for r in csv.DictReader(f.read_text().splitlines()[1:],delimiter='\t')}
 e=np.loadtxt(f.with_suffix('.events'),dtype='i8')
 e=e[np.argsort(e[:,1],kind='stable')]
 b=[v for i,u,v in e if 'sm75tree5build' in table[i]][1:]
 ts=[(table[i],u,v) for i,u,v in e if b[0]<=u<b[-1]]
 points=[]
 for j,(name,u,v) in enumerate(ts):
    if 'grouped2' not in name:continue
    i=next(i for i in range(j-1,j-35,-1) if 'merge13' in ts[i][0])
    segment=ts[max(0,i-12):j+10]
    gate=[r for r in segment if 'reduce_1Block' in r[0]]
    if len(gate)!=1:
        gate=[r for r in segment if 'reduce_1Block' in r[0] and abs(r[2]-u)<30000]
    assert len(gate)==1,(j,gate)
    g=gate[0][2]
    sg=next(r for r in segment if 'sigmoid_kernel' in r[0] and r[1]>=g)
    ml=next(r for r in segment if 'MulFunctor' in r[0] and r[1]>=sg[2])
    add=next(r for r in ts[j+1:j+12] if 'add' in r[0] and r[1]>=ml[2])
    points.append(dict(tag=tag,rank=rank,gate_us=(g-u)/1000,late_gate_us=max(0,g-u)/1000,late_sig_us=max(0,sg[2]-u)/1000,late_mul_us=max(0,ml[2]-u)/1000,w2_us=(v-u)/1000,tail_us=(add[2]-v)/1000,wait_us=max(0,ml[2]-v)/1000,add_us=(add[2]-add[1])/1000))
 n=len(b)-1
 rows.extend(points)
 agg.append(dict(tag=tag,rank=rank,windows=n,layers=len(points),gate_late_pct=round(100*sum(r['gate_us']>0 for r in points)/len(points),2),**{k:round(sum(r[k] for r in points)/n,3) for k in points[0] if k.endswith('_us')}))
save('join-timeline.csv',rows)
save('join-penalty.csv',agg)
