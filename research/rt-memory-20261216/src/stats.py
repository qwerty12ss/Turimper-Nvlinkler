from collections import defaultdict
from statistics import median,quantiles
import csv,sys
def stats(label):
 def rows(s):
  with open('data/'+label+s+'.csv') as f:return list(csv.DictReader(f))
 obs=defaultdict(lambda:defaultdict(dict));skips={};bad=0;total=0
 for r in rows(''):
  obs[r['case']][r['name']][int(r['rep'])]=float(r['us'])
 for r in rows('-bits'):
  key=r['case'],r['name'];v=int(r['skipped']),int(r['nblocks'])
  assert skips.setdefault(key,v)==v
  err=sum(int(r[s]) for s in ('score_diff_kept','top_id_diff','top_value_bitdiff'))
  bad+=err;total+=4096
  assert err==0
 for r in rows('-meta'):assert float(r['margin'])>=0
 with open('data/'+label+'-summary.csv','w') as f:
  w=csv.writer(f)
  w.writerow(['case','name','skip','groups','keys_bytes_saved','median_us','p10_us','p90_us','paired_pct','paired_us','wins','N'])
  for case,tab in obs.items():
   for name,o in sorted(tab.items()):
    assert set(o)==set(range(31));med=median(o.values());q=quantiles(o.values(),n=10)
    diff=[v-tab['base'][i] for i,v in o.items()]
    ratios=[100*(v/tab['base'][i]-1) for i,v in o.items()]
    x,y=skips.get((case,name),(None,None));w.writerow([case,name,x,y,16384*x if x!=None else None,round(med,4),round(q[0],4),round(q[-1],4),round(median(ratios),4),round(median(diff),4),sum(v<0 for v in diff),len(diff)])
   print(case,*[round(median(tab[s].values()),2) for s in sorted(tab)])
 print(label,total,bad)
if __name__=='__main__':
 for label in sys.argv[1:]: stats(label)
