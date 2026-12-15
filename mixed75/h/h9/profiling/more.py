from common import *
def detail(k,r):
 file,info,off,rows,names,ids,a,b,tags,ticks,h,m=get(k,r)
 raw=np.flatnonzero(tags>=0)
 assert np.array_equal(tags[raw],m[:,1])
 pp=int(h[:,0].sum());cats=stage_map(tags[raw])
 out=[];stage=[]
 for ph,lo,hi in [('pp',0,pp),('dec',pp,len(h))]:
  i,j=ticks[lo],ticks[hi]
  allids=ids[i:j]
  A=a[i:j];B=np.minimum(b[i:j],a[j])
  idxs=np.searchsorted(raw,np.arange(i,j),'right')-1
  top=cats[idxs]
  M=(max(rows)+1)
  binids=top*M+allids
  cnt=np.bincount(binids,minlength=M*len(labels))
  d=np.bincount(binids,weights=(B-A)/1e6,minlength=len(cnt))
  dt=np.diff(a[raw])
  ii=np.searchsorted(raw,[i,j]);x,y=ii
  for loc in np.argsort(d)[::-1]:
   if cnt[loc]==0:break
   cat,uid=divmod(loc,M);row=rows[uid];calls=cnt[loc];name=names[uid]
   out.append(dict(k=k,gpu=r+3,phase=ph,region=labels[cat],kernel_id=uid,ms_per_step=d[loc]/(hi-lo),calls=calls,total_ms=d[loc],avg_us=d[loc]*1e3/calls,marker=int(name.startswith('tag_')),name=name,grid='x'.join(row[q] for q in ['grid_x','grid_y','grid_z']),block='x'.join(row[q] for q in ['block_x','block_y','block_z']),stream=row['stream']))
  for cat in np.unique(top):
   hit=top==cat
   delta=np.r_[0,np.maximum(A[1:]-np.maximum.accumulate(B)[:-1],0)]
   st=dt[x:y][cats[x:y]==cat].sum()
   stage.append(dict(k=k,gpu=3+r,phase=ph,region=labels[cat],count=hi-lo,wall_ms_per_step=st/(hi-lo)/1e6,kernel_ms_per_step=(B-A)[hit].sum()/(hi-lo)/1e6,gap_before_kernel_ms=delta[hit].sum()/(hi-lo)/1e6))
 return out,stage
for k in map(int,sys.argv[1:]):
 res=[detail(k,r) for r in range(2)]
 for idx,name in enumerate(('kernel_stages','regions')):save(f'{name}{k}.csv',res[0][idx]+res[1][idx])
 print('Done',k,flush=True)
