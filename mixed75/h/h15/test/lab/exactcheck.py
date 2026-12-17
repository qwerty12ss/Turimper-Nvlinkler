import kl
from pathlib import Path
import json,sys,statistics as st
d=Path(__file__).parent
for name in sys.argv[1:]:
 r=list(map(json.loads, (d/'results'/name/'results.jsonl').read_text().splitlines()))
 assert len({a['id_hash'] for a in r})==len({a['text_hash'] for a in r})==1
 assert all(a['usage_ok'] and a['prompt_ids_equal'] and a['stopped'] and a['answer_ok'] and a['mismatch']==0 for a in r)
 for a in r:
  if a['cached']:assert a['quick14']==2 and a['repair15']==(2 if a['mode']==18 else 0),a['tag']
 a,b=sorted([a for a in r if a['phase']=='audit'],key=lambda x:x['mode'])
 x=kl.compare(a['tag'],b['tag'])
 assert x['n']==x['m']==x['positions']==x['same_bits']==x['common'] and not x['bad_argmax'] and not x['max'],x
 (d/(name+'-KL.json')).write_text(json.dumps(x,indent=2))
 print('PASS',name,x['same_bits'])
 for phase,key in [('clean','ttft_s'),('clean','wall_s'),('clean','prefill_s'),('timers','prepare')]:
  s=[a for a in r if a['phase']==phase and a['cached']]
  if not s:continue
  def val(a):
   if key=='prepare':return max(a['gpu'+str(j)]['ms']['prepared']-a['gpu'+str(j)]['ms']['before_prepare'] for j in (0,1))
   return a[key]*1e3
  dif=[]
  for i in range(0,len(s),2):
   x,y=sorted(s[i:i+2],key=lambda x:x['mode'])
   assert x['mode']==10 and y['mode']==18
   dif.append(round(val(x)-val(y),2))
  print(name,key,'median paired ms',st.median(dif),dif)
