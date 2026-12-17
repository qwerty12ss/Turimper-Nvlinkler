"""Robustness checks. Keep incomplete runs in separate rows."""
from aggregate import *
def main():
 rows=[];sens=[]
 for k in (64,128,256,512):
  x=load(A/'data'/f'shorta{k}.csv')
  for ds,seq in [('complete',[r for r in x if r['tag'].startswith('speed')]),('interrupted', [] if k!=256 else [json.loads(s) for s in (A/'private/partial-speeda256/results.jsonl').read_text().splitlines()])]:
   if not seq:continue
   n=len(seq)//4
   for m in ['window_ms','wall_s','ttft_s','visible_s','prefill_s','decode_tps']:
    groups=[seq[4*i:4*i+4] for i in range(n)]
    def f(g,a):return avg([u for u in g if u['graph'].upper()==a],m)
    pts=[(f(g,'S'),f(g,'B')) for g in groups]
    def delta(p):
     i,j=map(st.mean,zip(*p));return 100*(j/i-1)
    drops=[delta(pts[:i]+pts[i+1:]) for i in range(n)]
    rows.append(dict(k=k,subset=ds,metric=m,n=n,ratio_pct=delta(pts),median_paired_pct=st.median(100*(b/a-1) for a,b in pts),loo_min_pct=min(drops),loo_max_pct=max(drops),orders_B_first=delta([p for g,p in zip(groups,pts) if g[0]['graph'].upper()=='B']),orders_S_first=delta([p for g,p in zip(groups,pts) if g[0]['graph'].upper()=='S'])))
 w=[r for r in load(A/'data/six.csv') if r['phase']=='warm']
 for a,b in [('S','B'),('s','b'),('V','U'),('Ss','Bb')]:
  for k in (0,256,512):
   for m in ('wall_s','window_ms','decode_s','visible_stream','ttft_s'):
    pts=[]
    for h,t in itertools.product((256,512),('guide','print','scene')):
     if k and k!=h:continue
     part=[r for r in w if int(r['k'])==h and r['task']==t]
     def at(arm):
      y=[r for r in part if r['graph'] in arm]
      return avg(y,m)*(avg(y,'windows') if m=='window_ms' else 1)
     pts.append((at(a),at(b)))
    drops=[delta(pts[:i]+pts[i+1:]) for i in range(len(pts))]
    sens.append(dict(k=k or 'all',ref=a,candidate=b,n=len(pts),metric=m,delta_pct=delta(pts),median_task_pct=st.median(100*(b/a-1) for a,b in pts),slower=sum(int(b>a) for a,b in pts),loo_min_pct=min(drops),loo_max_pct=max(drops)))
 save('stability_short',rows);save('stability_long',sens)
if __name__=='__main__':main()
