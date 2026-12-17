"""Generate and enforce a measurement-based choice for the auxiliary H19 K7 harness only."""
from pathlib import Path
import math,csv,json
PAIR=('GPU-PAIR-B0','GPU-PAIR-B1')
BASE=Path(__file__).resolve().parents[1]
def choose(h19_default, *, uuids,transport,prompt_tokens,batch,tree,manifest):
 # The caller already knows its graph keys. Do this once per request, never inside capture.
 if (tuple(uuids)!=PAIR or transport!='SHM/direct' or tree!=138 or batch!=1 or h19_default!='S'):return h19_default
 if not isinstance(prompt_tokens,int) or prompt_tokens not in (262144,524288):return h19_default
 return 'B' if manifest.get(str(prompt_tokens))=='B' else h19_default
def certify(k):
 def rows(name):return list(csv.DictReader((BASE/'data'/name).open()))
 q=rows(f'fullkla{k}.csv')
 assert len(q)==2 and all(r['positions']==r['common']==r['same_bits']==r['n']==r['m'] and not float(r['max']) and not int(r['bad_argmax']) for r in q)
 res=rows('confirmroute512.csv' if k==512 else f'full{k}.csv')
 def reduction(metric):
  v,=[x for x in res if x['metric']==metric and x['ref']=='H19-S' and x['candidate']=='H19-B']
  return float(v['hi'])<0 and int(v['n'])==(32 if k==512 else 12) and int(v['win'])*2>int(v['n'])
 return reduction('window_ms') and reduction('wall_s')
if __name__=='__main__':
 manifest={str(1024*k):'B' for k in (256,512) if certify(k)}
 opts=dict(uuids=PAIR,transport='SHM/direct',batch=1,tree=138,manifest=manifest,prompt_tokens=262144)
 for key,v in [('tree',137),('batch',2),('transport','NVLink'),('uuids',PAIR[::-1]),('prompt_tokens',262145),('manifest',{})]:
  assert choose('S',**{**opts,key:v})=='S'
 for k in (64,128,255,256,512):
  old='S' if k>=256 else 'B'
  selected=choose(old,**{**opts,'prompt_tokens':1024*k})
  assert selected==manifest.get(str(1024*k),old)
  print(k,old,selected)
 (BASE/'data'/'route.json').write_text(json.dumps(manifest,indent=2)+'\n')
