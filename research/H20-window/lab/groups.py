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
 for label,pat in [('P12','QKVZ QSA_projection Out lm_head lm_reorder'),('HC_pair','HC_down HC_up'),('GDN_pair','commit GDN_verify'),('QSA_logits','score'),('expert','W13 W2'),('route+cache','route expert_cache outer_moe'),('push','push'),('prep','GDN_hist GDN_terms GDN_K4'),('draft','draft'),('HC_norm','HC_norm')]:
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
 for lab in ('P12','HC_pair','GDN_pair','QSA_logits','expert','route+cache','push','prep','draft','HC_norm','rest','gap'):
    d[lab]+=0
 d['four_busy']=sum(d['busy_'+g] for g in ('P12','HC_pair','GDN_pair','QSA_logits'))
 d['four_excl']=sum(d[g] for g in ('P12','HC_pair','GDN_pair','QSA_logits'))
 print(tag,*[round(d[x]) for x in ('period','P12','HC_pair','GDN_pair','QSA_logits','four_busy','four_excl','expert','push','draft','gap','overlap')])
 out.append(dict(tag=tag,**{k:round(v,3) for k,v in sorted(d.items())}))
save('groups.csv',out)
