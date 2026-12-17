"""Diagnose an evaluator false negative. The official grader is kept unchanged."""
from aggregate import *
import re
def run():
 p=A.parent/'qwen4-35b-sm75-tp2-20261204/performance/weicj-fp8-repeat-tp2-20261211'
 sys.path.insert(0,str(p))
 from grade import grade,parse
 rows=[]
 noun=r'\bгор\b'
 for k,t in itertools.product((256,512),('guide','print','scene')):
  ref=A.parent/'H15-audit/results'/f'H15-{k}-{t}-warm'
  g=grade(ref,t)
  official=g.copy()
  x=parse((ref/f'{t}.txt').read_text())[0]
  z=x.get('facts',{}).get('distant','')
  if t=='guide' and re.search(noun,z,re.I):g['distant']=True
  rows.append(dict(k=k,task=t,official=sum(official.values()),failed=' '.join(k for k,v in official.items() if not v),with_alternate_rule=sum(g.values()),distant=z,produced=x.get('produced',''),unpacked=x.get('unpacked','')))
 assert all(not re.search(noun,s,re.I) for s in ['город','города','Горящий фонарь','горизонт','горы'])
 assert sum(q['official'] for q in rows)==91 and sum(q['with_alternate_rule'] for q in rows)==92
 save('review',rows)
if __name__=='__main__':run()
