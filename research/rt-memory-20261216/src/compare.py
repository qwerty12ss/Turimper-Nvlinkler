import csv,statistics as st,collections as c
rt={'RT','SBT','crop','cert'}
data=c.defaultdict(lambda:c.defaultdict(dict))
for r in csv.DictReader(open('data/final.csv')): data[r['case']][r['name']][int(r['rep'])]=float(r['us'])
skips={}
for r in csv.DictReader(open('data/final-bits.csv')):
 assert all(int(r[k])==0 for k in ['score_diff_kept','top_id_diff','top_value_bitdiff','mask_extra_skipped'])
 skips[r['case'],r['name']]=int(r['skipped'])
with open('data/compare.csv','w') as f:
 w=csv.writer(f);w.writerow(['case','GH19_us','Ginline_us','GTC_us','fast_no_ray','fast_no_ray_us','fast_RT','fast_RT_us','RT_slower_us_paired','RT_wins','N','skip_RT','skip_inline','skip_TC','ray_wins_vs_inline_same_stream','ray_wins_vs_TC_same_stream'])
 for key,d in data.items():
  def med(k):return st.median(d[k].values())
  best=min(set(d)-rt,key=med);ray=min(rt,key=med);e=[d[ray][i]-d[best][i] for i in range(31)]
  assert len(d)==14
  result=[key,med('GH19'),med('Ginline'),med('GTC'),best,med(best),ray,med(ray),round(st.median(e),4),sum(v<0 for v in e),31,skips[key,ray],skips[key,'Ginline'],skips[key,'GTC'],*[sum(d[ray][i]<d[x][i] for i in range(31)) for x in ('inline','TC')]]
  w.writerow(result);print(*result)
