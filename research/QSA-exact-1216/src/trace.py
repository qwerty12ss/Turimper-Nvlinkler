"""CUPTI. First and final partial windows skipped as in H19."""
import collections,csv,re,sys,os
from pathlib import Path
import numpy as np
from collections import Counter
raw=Path('private/events') if Path('private/events').is_dir() else Path(Path('root').read_text().strip())
def analyze(file):
    lines=file.read_text().splitlines()
    for k in ('dropped','invalid','boundary_excluded','alloc_fail_process'):
        assert re.search(r'\b'+k+r'=0\b',lines[0])
    table={int(r['id']):r for r in csv.DictReader(lines[1:],delimiter='\t')}
    e=np.loadtxt(file.with_suffix('.events'),dtype='i8')
    e=e[np.argsort(e[:,1],kind='stable')]
    assert sum(int(x['calls']) for x in table.values())==len(e)
    def starts(pattern,col=1):
        return e[np.isin(e[:,0],[k for k,x in table.items() if pattern in x['kernel']]),col]
    b=starts('sm75tree5build',2)
    a=starts('_prepare_dflash_inputs_kernel')
    a=a[(a>b[0])&(a<b[-1])][1:]
    b=b[1:]
    n=len(b)-1
    assert len(a)==n
    t=e[(e[:,1]>=b[0])&(e[:,1]<b[-1])]
    ws=np.searchsorted(b,t[:,1],side='right')-1
    in_draft=t[:,1]>=a[ws]
    elapsed=(b[-1]-b[0])/n/1000
    start=b[0]
    end=b[-1]
    events=[]; names={};sums=Counter();calls=Counter()
    for (i,u,v),d in zip(t,in_draft):
        i=int(i)
        r=table[i]
        g=tuple(int(r['grid_'+x]) for x in 'xyz')
        v=min(end,v)
        name=r['kernel']
        key=('D' if d else 'V',i)
        names[key]=name,g
        events.extend([(int(u),1,key),(int(v),-1,key)])
        sums[key]+=v-u
        calls[key]+=1
    return n,elapsed,start,end,events,names,sums,calls
def group(name):
 for pat,cat in [('three1D','addr'),('three_exact','addr'),('score19','score'),('qsa_select','sel'),('qsel7compact','sel'),('nccl','nccl'),('dense19','dense19'),('4coop','attn'),('qsa_merge_splitk','attn'),('reshape_and_cache','KV'),('hist_update','GDN_hist'),('prepare_terms','GDN_terms'),('layer_norm_fwd','GDN_norm'),('qsa','QSA_extra'),('mrope','RoPE'),('rope_gate','RoPE'),('RMSNorm','rmsnorm'),('act_and_mul','shared_act'),('dot_kernel','shared_gate'),('seppia','expert_cache'),('memcpy','copy'),('elementwise','pointwise'),('gather_kernel','gather'),('splitKreduce','reduction'),('humming','humming')]:
  if pat in name:return cat
 return 'misc'
def save(path,rows):
 with open(path,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
tag=os.getenv('TAG','a')
label='' if tag=='a' else tag
for k in sys.argv[1:]:
 rr=[];details=[];tags=collections.defaultdict(list)
 for f in sorted(raw.glob(f'trace{tag}{k}-*-fox-18-tp*-*.tsv')):
  run=int(f.name.split('-')[1]);rank=int(f.name.split('-tp')[1][0])
  mode='B4' if run in (1,2) else 'H19'
  n,total,start,end,events,names,sums,calls=analyze(f)
  kernel=Counter();count=Counter();t=Counter();active=Counter()
  for key,(name,g) in names.items():
   cat=group(name) if key[0]=='V' else 'draft'
   kernel[cat]+=sums[key]/n/1e3
   count[cat]+=calls[key]/n
   details.append(dict(k=k,rank=rank,run=run,arm=mode,phase=key[0],cat=cat,kernel=name,grid='x'.join(map(str,g)),calls=calls[key]/n,us=sums[key]/n/1e3))
  last=start;tail='other'
  for stamp,sign,key in sorted(events):
   gap=(stamp-last)/n/1e3
   if gap>0:
    if active:t['busy']+=gap
    else:t['gap']+=gap;t['gap_'+tail]+=gap
   cat=group(names[key][0]) if key[0]=='V' else 'draft'
   active[cat]+=sign
   if not active[cat]:del active[cat]
   last=stamp;tail=cat
  assert abs(count['sel']-10)<.01 and abs(count['score']-10)<.01,count
  assert (mode=='B4')==any('qsel7compact' in name for name,_ in names.values())
  agg=dict(k=k,run=run,rank=rank,arm=mode,windows=n,total=total,busy=t['busy'],gap=t['gap'],qsa_gap=sum(t['gap_'+g] for g in ('addr','score','sel')),local=sum(kernel[g] for g in ('addr','score','sel')))
  for g in ['addr','score','sel','nccl','draft','attn','dense19','misc']:agg[g]=kernel[g]
  rr.append(agg);tags[mode].append(agg)
 save(f'data/trace{label}{k}.csv',rr);save(f'data/trace{label}{k}-details.csv',details)
 print(k,'GPU time per window in us, traced')
 for m,v in tags.items():print(m,' '.join(f'{key}={np.mean([y[key] for y in v]):.1f}' for key in list(v[0])[5:]))
