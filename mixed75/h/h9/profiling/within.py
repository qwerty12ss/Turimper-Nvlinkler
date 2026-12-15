from common import *
from hardware import cols
def run(k,r):
 data=np.load(F/f'metrics{k}-{r}.npz');t=data['time_ns'];x=data['raw']
 stages=np.load(F/f'stage{k}-{r}.npz')
 mm=stages['time'];cat=stages['cat'];before=np.r_[t[0],t[:-1]];dt=t-before
 phases=[v for v in read(F/f'phases{k}.csv') if int(v['gpu'])==r+3]
 records=[]
 def add(phase,name,L,R,margin):
  if not len(L):return
  # Only counter samples separated from both timestamp boundaries by the stated margin.
  ind=np.searchsorted(L,before-margin,'right')-1
  ok=(ind>=0)&(t+margin<=R[ind])&(dt>0)&(dt<500000)
  if ok.sum()<40:return
  v=x[ok];w=dt[ok]
  rec=dict(k=k,gpu=3+r,phase=phase,region=name,guard_us=margin/1e3,samples=len(w),segments=len(np.unique(ind[ok])),total_segments=len(L),in_ms=w.sum()/1e6,region_ms=(R-L).sum()/1e6)
  avg=np.average(v,axis=0,weights=w)
  rec.update({key:round(float(avg[c]),3) for c,key in cols.items()});records.append(rec)
 for p in phases:
  A,B=int(p['start_ns']),int(p['stop_ns'])
  for code in np.unique(cat):
   j=np.flatnonzero((mm[:-1]>=A)&(mm[1:]<=B)&(cat[:-1]==code))
   for margin in (250000,50000):
    add(p['phase'],labels[code],mm[j],mm[j+1],margin)
 file,info,off,rows,names,ids,a,b,tags,ticks,h,m=get(k,r)
 for p in phases:
  A,B=int(p['start_ns']),int(p['stop_ns'])
  groups=defaultdict(list)
  for uid,n in names.items():
   group=None
   if 'qsa_sparse_paged_gqa_splitk_wmma' in n:group='attention_WMMA'
   if 'gdn_forward_kernel' in n:group='GDN_forward'
   if n.startswith('humming<'):group='Humming'
   if 'persistent_topk_kernel' in n:group='top_k'
   if n.startswith('(anonymous namespace)::fixed'):group='stable_sort'
   if n.startswith('prefill<'):group='index'
   if n.startswith('cutlass::Kernel2') and 's161616gemm' in n:group={'970':'target_head','768':'draft_projection','788':'draft_projection'}.get(rows[uid]['grid_y'])
   if group: groups[group].append(uid)
  for group,pick in groups.items():
   ix=np.flatnonzero(np.isin(ids,pick)&(a>=A-off)&(b<=B-off))
   add(p['phase'],'kernel_'+group,a[ix]+off,b[ix]+off,200000)
 return records
for k in map(int,sys.argv[1:]):
 res=run(k,0)+run(k,1)
 save(f'within{k}.csv',res)
 for item in res:
  if item['gpu']==3:print(k,item['phase'],item['region'],item['samples'],*[round(item[key],1) for key in ('sm_active','tensor_or_fp16x2','dram_read','dram_write')],flush=True)
