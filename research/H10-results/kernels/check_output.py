from pathlib import Path
import numpy as np,sys,json,hashlib,csv
base=Path(__file__).parent.resolve()
src=base.parent/'tp2-long-1213'
sys.path.insert(0,str(src))
s=(src/'analyze.py').read_text()
z={}
exec(s[:s.index('from stage_metrics')]+s[s.index('import subprocess,tempfile'):s.index('def run(k,lab')],z)
records=[]
for verified in sorted((base/'results').glob('*/*-core-L/verified.json')):
 d=verified.parent
 if d.parent.name.startswith('audit'):continue
 info=json.loads(verified.read_text())
 t=info['task']
 text=(d/(t+'.txt')).read_text()
 checks,_=z['quality'](d,t)
 r=dict(name=d.parent.name,k=info['k'],passed=sum(map(bool,checks.values())),nchecks=len(checks),git_apply=z['checkdiff'](text) if t=='diffedit' else '',**checks)
 records.append(r)
 if not all(checks.values()):print(d.parent.name,d.name,checks)
with (base/'checks.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
 w.writeheader()
 w.writerows(records)
