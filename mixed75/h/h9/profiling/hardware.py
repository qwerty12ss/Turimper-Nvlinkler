from common import *
import duckdb
q=duckdb.connect()
q.execute("set threads=2;set memory_limit='2GB'")
def arr(path,r):
 typ=281479271677955+r
 def sql(t,cols='*',where=''):return q.sql(f"select {cols} from '{path}/{t}.parquet' {where}")
 head=sql('TARGET_INFO_SESSION_START_TIME').fetchall()[0][0]
 names={v[3]:v[4] for v in sql('TARGET_INFO_GPU_METRICS',where=f'where typeId={typ}').fetchall()}
 assert len(names)==36 and 'Tensor' in names[9] and 'DRAM' in names[22]
 q.execute("SET threads=1")
 data=sql('GPU_METRICS','timestamp,metricId,value',where=f'where typeId={typ}').fetchnumpy()
 assert len(data['timestamp'])%36==0
 assert (data['metricId'].reshape(-1,36)==np.arange(36)).all()
 times=data['timestamp'][::36].astype('i8')+head
 x=data['value'].reshape(-1,36)
 order=np.argsort(times,kind='stable')
 return times[order],x[order],names
cols={2:'gr',7:'sm_active',8:'sm_issue',9:'tensor_or_fp16x2',16:'warps',22:'dram_read',23:'dram_write',25:'nv_rx_req',27:'nv_rx_res',29:'nv_tx_req',31:'nv_tx_res',32:'pcie_rx',33:'pcie_tx'}
def aggregate(k,r):
 path=T/f'Q{k}'
 times,x,names=arr(path,r)
 print(k,r,len(times),times[0],times[-1],np.percentile(np.diff(times),[0,50,99,100]),'raw max',x.max(axis=0).tolist()[:24],flush=True)
 np.savez_compressed(F/f'metrics{k}-{r}.npz',time_ns=times,raw=x.astype(np.uint32),metrics=np.asarray([names[i] for i in range(36)]))
 phases=[v for v in read(F/f'phases{k}.csv') if int(v['gpu'])==3+r]
 thermal=[v for v in read('thermal.csv') if int(v['card'])==3+r]
 out=[]
 for p in phases:
  A,B=int(p['start_ns']),int(p['stop_ns'])
  l,u=np.searchsorted(times,[A,B])
  print(p['phase'],'head/tail',(A-times[0])/1e9,(times[-1]-B)/1e9,'n',u-l,flush=True)
  l=max(1,l)
  w=np.diff(times[l-1:u]);d=x[l:u]
  ok=(w>0)&(w<500000)
  w=w[ok];d=d[ok]
  sm=dict(coverage_pct=float(w.sum())*100/(B-A),k=k,gpu=r+3,phase=p['phase'],samples=len(w),median_period_us=np.median(w)*.001,max_gap_us=w.max()*.001)
  for col,key in cols.items():
   sm[key]=round(float(np.average(d[:,col],weights=w)),4)
   sm[key+'_p95']=np.percentile(d[:,col],95)
  sm['dram_sum']=sm['dram_read']+sm['dram_write']
  th=[a for a in thermal if A<float(a['ts'])*1e9<B]
  sm['sensors']=len(th)
  for key in ['MHz','mem_MHz','mV','power_W','core_C','hot_candidate_C','cap','thermal','used_MiB','free_MiB','gpu_pct','mem_pct','fan']:
   nums=[float(x[key]) for x in th if x[key]!='']
   if not nums: continue
   sm[key]=round(float(np.mean(nums)),3)
   sm[key+'_max']=max(nums)
   sm[key+'_min']=min(nums)
  print({a:sm[a] for a in ['gpu','phase','sm_active','sm_issue','tensor_or_fp16x2','dram_read','dram_write','power_W','core_C_max','used_MiB_max','MHz']})
  out.append(sm)
 return out
if __name__=='__main__':
 for k in map(int,sys.argv[1:]):save(f'hw{k}.csv',aggregate(k,0)+aggregate(k,1))
