from common import *
def process(k,r):
 file,info,off,rows,names,ids,a,b,tags,ticks,h,m=get(k,r)
 print(file.name,info[:211],len(a),len(ticks),len(h),len(m),sum(tags>=0),flush=True)
 assert 'dropped=0 invalid=0' in info and 'alloc_fail_process=0' in info
 assert len(ticks)==len(h)+1
 raw=np.flatnonzero(tags>=0)
 assert np.array_equal(tags[raw],m[:,1])
 print('marker timing delta us',np.percentile((m[:,0]-a[raw]-(m[0,0]-a[raw[0]]))/1e3,[0,50,100]),'first offset us',(a[ticks[0]]+off-h[0,2])/1e3)
 t=a[ticks]; pp=int(h[:,0].sum()); assert np.array_equal(h[:,0],np.arange(len(h))<pp)
 out=[];kern=[];summary=[]
 s_map=stage_map(tags[raw]); cats=np.unique(s_map)
 for wi,(il,ir) in enumerate(zip(ticks[:-1],ticks[1:])):
  lo,hi=np.searchsorted(raw,[il,ir])
  clock=np.diff(m[lo:hi+1,0])
  ns=np.bincount(s_map[lo:hi],weights=clock,minlength=len(labels))
  tc=np.bincount(tags[raw[lo:hi]],minlength=len(labels))
  ar=a[il:ir];br=np.minimum(b[il:ir],t[wi+1])
  gaps=np.maximum(ar[1:]-np.maximum.accumulate(br)[:-1],0).sum()+max(0,t[wi+1]-br.max())
  load=(br-ar).sum();dt=t[wi+1]-t[wi];overlap=load+gaps-dt
  payload=dict(k=k,gpu=3+r,phase='pp' if wi<pp else 'dec',idx=wi if wi<pp else wi-pp,start_ns=int(off+t[wi]),stop_ns=int(off+t[wi+1]),n_tokens=int(h[wi,4]-(h[wi+1,4] if wi+1<pp else 0)) if wi<pp else 0,ms=clock.sum()/1e6,kernel_sum_ms=load/1e6,idle_ms=gaps/1e6,overlap_ms=overlap/1e6,mark_ms=(br[tags[il:ir]>=0]-ar[tags[il:ir]>=0]).sum()/1e6,kernels=ir-il,moe_calls=tc[6],qsa_calls=tc[4],tp_calls=tc[11],cache_calls=tc[13])
  payload.update({labels[c]:ns[c]/1e6 for c in cats})
  out.append(payload)
 for phase,l,u in [('pp',0,pp),('dec',pp,len(h))]:
  if l==u:continue
  block=out[l:u];tr=np.array([i['ms'] for i in block])
  sm=dict(k=k,gpu=3+r,phase=phase,count=u-l,start_ns=out[l]['start_ns'],stop_ns=out[u-1]['stop_ns'],total_ms=tr.sum(),median_ms=np.median(tr),p95_ms=np.percentile(tr,95),max_ms=tr.max(),total_kernels=sum(x['kernels'] for x in block))
  sm.update({key:np.mean([i[key] for i in block]) for key in list(block[0])[7:]})
  summary.append(sm);print(phase,u-l,round(tr.sum(),3),dict(Counter(i['moe_calls'] for i in block)),dict(Counter(i['tp_calls'] for i in block)),round(sm['ms'],4),flush=True)
  i,j=ticks[l],ticks[u]
  ident=ids[i:j];D=(np.minimum(b[i:j],t[u])-a[i:j])/1e3;E=np.argsort(ident);ii=ident[E];DD=D[E]
  starts=np.r_[0,np.flatnonzero(np.diff(ii))+1,len(ii)]
  for left,right in zip(starts[:-1],starts[1:]):
   q=ii[left];row=rows[q]; dd=DD[left:right]
   kern.append(dict(k=k,gpu=r+3,phase=phase,id=q,calls=len(dd),total_ms=dd.sum()/1e3,ms_per_step=dd.sum()/1e3/(u-l),avg_us=dd.mean(),p95_us=np.percentile(dd,95),max_us=dd.max(),grid='x'.join(row[q] for q in ['grid_x','grid_y','grid_z']),block='x'.join(row[q] for q in ['block_x','block_y','block_z']),stream=row['stream'],name=names[q]))
 np.savez_compressed(F/f'stage{k}-{r}.npz',time=a[raw]+off,cat=s_map)
 return out,summary,kern
if __name__=='__main__':
 for k in map(int,sys.argv[1:]):
  groups=[process(k,r) for r in range(2)]
  for j,key in enumerate(('steps','phases','kernels')):
   a=groups[0][j]+groups[1][j]
   if j==2:a.sort(key=lambda i:(i['gpu'],i['phase'],-i['total_ms']))
   save(F/f'{key}{k}.csv',a)
