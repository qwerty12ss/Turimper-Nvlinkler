import csv,statistics as st,collections as co
d=co.defaultdict(list)
for r in csv.DictReader(open('data/prof.csv')):
 t=int(r['start_ns']);e=int(r['end_ns']);assert 0<t<e
 d[r['capture'],r['name']].append((t,e,r['kernel'],r['stream']))
with open('data/intervals.csv','w') as f,open('data/timeline.csv','w') as g:
 w=csv.writer(f);z=csv.writer(g)
 w.writerow(['capture','name','rep_min','rep_max','W13_raw','W13_fused','optix_kernel','intersect','overlap_count','after_W13_to_W2','W2','all'])
 z.writerow(['capture','name','rep','kernel','stream','start_us','end_us'])
 for (cap,name),v in d.items():
  series=[];wave=[];n=0
  for a,b,k,s in v:
   label=('W2' if 'grouped2' in k else 'raw' if 'merge13ILi3' in k else 'fused' if 'merge13ILi0' in k else 'optix' if 'NVIDIA internal' in k else 'copy' if k.startswith('memcpy') else 'act')
   wave.append((a,b,label,s))
   if label!='W2':continue
   n+=1;t=wave[0][0];assert b>=max(x[1] for x in wave)
   q={k:((i-t)/1000,(j-t)/1000) for i,j,k,h in wave}
   assert len(q)==len(wave)
   for i,j,k,h in wave:z.writerow([cap,name,n,k,h,*q[k]])
   wave=[]
   if n<=4:continue
   def dur(k):return q[k][1]-q[k][0] if k in q else 0
   ov=max(0,min(q['optix'][1],q['fused'][1])-max(q['optix'][0],q['fused'][0])) if 'optix' in q and 'fused' in q else 0
   delay=q['W2'][0]-max(q.get('raw',(0,0))[1],q.get('fused',(0,0))[1])
   series.append([dur('raw'),dur('fused'),dur('optix'),ov,int(ov>0),delay,dur('W2'),q['W2'][1]])
  assert n==32 and not wave
  w.writerow([cap,name,5,32,*[round(st.median(x),3) if j!=4 else sum(x) for j,x in enumerate(zip(*series))]])
