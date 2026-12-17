import statistics as s,csv,sys
def read(n):return list(csv.DictReader(open('data/'+n+'.csv')))
rows=[]
for nm in sys.argv[1:]:
 a=read(nm);check=read(nm+'-check')
 for k in sorted({int(x['k']) for x in a}):
  split=read('split'+str(k))
  def time(h,f):
   v=[float(x['us']) for x in a if int(x['k'])==k and int(x['h'])==h and int(x['force'])==f]
   assert len(v)==25
   return s.median(v)
  for h in (11,12):
   c=[x for x in check if int(x['k'])==k and int(x['h'])==h and int(x['force'])==0]
   assert len(c)==10
   b=[x for x in split if int(x['group'])==16 and int(x['H'])==h]
   assert all(int(x[t])==0 for x in c for t in ['score_diff','miss','top_diff'])
   ref=time(0,0);new=time(h,0)
   rows.append(dict(k=k,h=h,rank=-1 if k<=128 else 0,all_layer_windows=len(b),model_bytes_saved_pct=100*(1-s.mean(float(x['bytesfrac']) for x in b)),
        profiled_groups=sum(int(x['warps']) for x in c),refined=sum(int(x['keep']) for x in c),
        qsa19_us=ref,screen_only_us=time(h,-1),free_threshold_us=new,force_all_us=time(h,1),
        best_case_reduction_pct=100*(1-new/ref),omitted_winners=0,score_diff_kept=0))
with open('data/planes-summary.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(sorted(rows,key=lambda a:(a['k'],a['h'])))
