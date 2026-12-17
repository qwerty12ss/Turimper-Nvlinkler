"""Reproduce table exports on CPU. Keep sessions, selector, length and task as separate contrasts."""
import sys,csv,statistics as st,itertools,json,math,hashlib
from pathlib import Path
from collections import defaultdict
A=Path(__file__).resolve().parents[1]
B=A.parent/'QSA-nvlink-recheck-1217'
out=A/'summary';out.mkdir(exist_ok=True)
def load(p):
 if not p.is_file():return []
 with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
 if not rows:return
 with (out/(name+'.csv')).open('w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');c.writeheader();c.writerows(rows)
def avg(r,m):return st.mean(float(x[m]) for x in r)
def fields(r,ms):return {key:avg(r,key) for key in ms}
def contrast(g,h,metric):
 a,b=avg(g,metric),avg(h,metric)
 return dict(metric=metric,split=a,local=b,delta=b-a,pct=100*(b-a)/a)
def pairs(a,b,phase):
 if phase=='six':
  return [('H19','Ss','Bb'),('H15','V','U')] if a==A else [('H19','S','B'),('B4','s','b'),('B4 split vs H19 split','S','s'),('B4 local vs H19 local','B','b')]
 return [('H19','Ss','Bb'),('H15','V','U')] if a==A else [('H15','V','U'),('H19','S','B'),('B4','s','b')]
def run():
 long=[];summary=[];lat=[];profiles=[];prop=[];accept=[];hw=[];cold=[];checks=[];info=[]
 for d,sess in [(A,'A'),(B,'B')]:
  data=d/'data'
  for job in ['fox','cards','color']:
   for k in (64,80,96,112,128,256,384,512):
    if d==A and job!='fox':continue
    tag=('a' if d==A else job)+str(k)
    x=load(data/('short'+tag+'.csv'))
    if not x:continue
    assert all(int(r['prompt'])==k*1024 and int(r['image_tokens'])==1024 for r in x)
    assert len({tuple(r[z] for z in ('id_hash','text_hash','generated','windows','accepted','drafted')) for r in x})==1
    assert all(int(r['mismatch'])==0 and float(r['preemptions'])==0 for r in x)
    if job=='fox':assert all(r['answer_ok']=='True' for r in x)
    for r in x:
     if int(r['cached'])==0:
      cold.append(dict(session=sess,job=job,k=k,graph=r['graph'],**{j:r[j] for j in ('prefill_s','prompt','ttft_s','visible_s','wall_s','generated','cached','image_tokens','encoder14')}))
    audit=load(data/('kl'+tag+'.csv'))
    assert audit and all(u['n']==u['m']==u['positions']==u['same_bits']==u['common']==x[0]['generated'] and float(u['max'])==0 and int(u['bad_argmax'])==0 for u in audit)
    checks.append(dict(session=sess,job=job,k=k,n=len(x),generated=x[0]['generated'],hash=x[0]['id_hash'],correct=x[0]['answer_ok'],windows=x[0]['windows'],accepted=x[0]['accepted'],proposed=x[0]['drafted'],checks=len(audit),positions=sum(int(u['positions']) for u in audit),KL_max=0))
    clean=[r for r in x if r['tag'].startswith(('speed','control','h15'))]
    stats=load(data/('paired'+tag+'.csv'))+load(data/('control'+tag+'.csv'))
    for mode,a,b in pairs(d,sess,'short'):
     g=[r for r in clean if r['graph'] in a];h=[r for r in clean if r['graph'] in b]
     assert len(g)==len(h) and g and len({u['cached'] for u in g+h})==1
     ctx=dict(session=sess,job=job,k=k,version=mode)
     for field in ('window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','prefill_s','accepted_pct'):
      v=contrast(g,h,field)
      [s]=[u for u in stats if u['metric']==field and u['ref']==a and u['candidate']==b]
      assert abs(v['pct']-float(s['delta_pct']))<1e-6
      lat.append(dict(**ctx,**v,n_each=len(g),groups=s['n'],lo=s['lo'],hi=s['hi'],wins=s['wins'],split_median=st.median(float(y[field]) for y in g),local_median=st.median(float(y[field]) for y in h),cached=g[0]['cached']))
  cases=load(data/('six.csv' if d==A else 'replica.csv'))
  qualities=load(data/'quality.csv')
  kl=load(data/('six-kl.csv' if d==A else 'replica-kl.csv'))
  for k,t in itertools.product((256,512),('guide','print','scene')):
   group=[x for x in cases if x['task']==t and int(x['k'])==k]
   if not group:continue
   assert all(int(x['prompt'])==1024*k and int(x['image'])==1024 and x['finish']=='stop' for x in group)
   assert len({tuple(r[z] for z in ('request_sha256','image_sha256','input_sha256','ids_sha256','answer_sha256','generated','windows','accepted','proposed')) for r in group})==1
   audit=[u for u in kl if '-'+str(k)+'-'+t+'-' in u['ref']]
   if audit:
    assert all(u['n']==u['m']==u['positions']==u['same_bits']==u['common']==group[0]['generated'] and float(u['max'])==0 and int(u['bad_argmax'])==0 for u in audit)
    checks.append(dict(session=sess,job=t,k=k,n=len(group),generated=group[0]['generated'],hash=group[0]['ids_sha256'],correct=all(r['same_ids']==r['same_text']==r['same_h14_ids']=='True' for r in group),windows=group[0]['windows'],accepted=group[0]['accepted'],proposed=group[0]['proposed'],checks=len(audit),positions=sum(int(u['positions']) for u in audit),KL_max=0))
   q=[r for r in qualities if int(r['k'])==k and r['task']==t]
   if q:assert len({(x['passed'],x['failed']) for x in q})==1
   w=[x for x in group if x['phase']=='warm']
   if len(w)!=(6 if d==A else 4):continue
   assert all(int(x['cached'])=={256:260352,512:523008}[k] and int(x['hit'])>0 for x in w)
   for mode,a,b in pairs(d,sess,'six'):
    g=[x for x in w if x['graph'] in a];h=[x for x in w if x['graph'] in b]
    assert len(g)==len(h) and g
    ctx=dict(session=sess,k=k,job=t,version=mode)
    for field in ('window_ms','decode_s','decode_tps','ttft_s','visible_stream','wall_s','prefill_s','accepted_pct'):
     long.append(dict(**ctx,**contrast(g,h,field),n_each=len(g),generated=w[0]['generated'],cached=w[0]['cached']))
    for arm,batch in [('reference',g),('candidate',h)]:
     info.append(dict(**ctx,arm=arm,**fields(batch,('generated','cached','accepted','proposed','windows','window_ms','wall_s','decode_s','ttft_s','visible_stream','prefill_s','decode_tps','accepted_pct'))))
   accept.append(dict(session=sess,k=k,job=t,generated=w[0]['generated'],reasoning=w[0]['reasoning_tokens'],windows=w[0]['windows'],accepted=w[0]['accepted'],proposed=w[0]['proposed'],accept_pct=w[0]['accepted_pct'],archive=all(r['same_ids']==r['same_text']=='True' for r in group),quality=q[0]['passed'] if q else '',failed=q[0]['failed'] if q else '',cold_prefill_s=group[0]['prefill_s'],cold_wall_s=group[0]['wall_s'],cold_graph=group[0]['graph'],cached=w[0]['cached'],checks=len(audit)))
  raw=load(data/'spans.csv')
  for k in sorted({int(x['k']) for x in raw}):
   for mode,a,b in pairs(d,sess,'short'):
    g=[r for r in raw if int(r['k'])==k and r['graph'] in a];h=[r for r in raw if int(r['k'])==k and r['graph'] in b]
    if not g or not h:continue
    assert all(float(r['all_barriers'])==12 and float(r['joins'])==10 for r in g)
    assert all(float(r['all_barriers'])==2 and float(r['joins'])==0 for r in h)
    for field in ('score','select','barrier','join','other','span'):
     profiles.append(dict(session=sess,k=k,version=mode,**contrast(g,h,field)))
  for p in sorted(data.glob('metrics*/phases.csv')):
   hp=[x for x in load(p) if x['phase']=='decode_steady']
   for key in sorted(set((x['gpu'],x['mode'][1].upper() if d==A else x['mode'][1]) for x in hp)):
    r=[x for x in hp if (x['gpu'],x['mode'][1].upper() if d==A else x['mode'][1])==key]
    good=[x for x in r if x['usable']=='True']
    hw.append(dict(session=sess,k=int(p.parent.name[8:]),gpu=key[0],graph=key[1],all=len(r),usable=len(good),**(fields(good,('coverage_pct','sm_active','sm_issue','tensor_or_fp16','warps','dram_read','dram_write','nv_rx_req','nv_rx_res','nv_tx_req','nv_tx_res','pcie_rx','pcie_tx')) if good else {})))
 for sess,mode in sorted(set((r['session'],r['version']) for r in info)):
  for k in (0,256,512):
   sel=[r for r in info if r['session']==sess and r['version']==mode and k in (0,r['k'])]
   if not sel:continue
   totals=[]
   for arm in ('reference','candidate'):
    part=[r for r in sel if r['arm']==arm]
    t={m:sum(r[m] for r in part) for m in ['generated','windows','accepted','proposed','wall_s','decode_s','ttft_s','visible_stream','prefill_s']}
    t.update(
     decode_tps=(t['generated']-len(part))/t['decode_s'],window_ms=t['decode_s']*1000/t['windows'],accepted_pct=100*t['accepted']/t['proposed'])
    totals.append(t)
   for m in ('wall_s','decode_s','window_ms','decode_tps','accepted_pct','ttft_s','visible_stream','prefill_s'):
    summary.append(dict(session=sess,version=mode,k=k or 'all',tasks=len(sel)//2,**contrast([totals[0]],[totals[1]],m)))
 for name,rows in [('short',lat),('six',long),('by_task',info),('aggregate',summary),('profile_us',profiles),('checks',checks),('quality',accept),('cold',cold),('hardware',hw)]:save(name,rows)
 for r in summary:
  if r['k']=='all' and r['metric']=='wall_s':print(r)
if __name__=='__main__':run()
