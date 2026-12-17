"""Read-only, check that both target graphs were captured with every requested specialization."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('engine',type=Path)
p.add_argument('--log',type=Path)
p.add_argument('--startup',action='store_true',help='check capture only, no request logs required')
args=p.parse_args()
engine=args.engine
state=json.loads((engine/'.h10_compute.json').read_text())
for rel,expected in state['files'].items():
    assert hashlib.sha256((engine/rel).read_bytes()).hexdigest()==expected,rel
log=(args.log or engine/'engine.log').read_text(errors='replace')
choices=state['choices']
bad=[]
def require(tag):
    n=log.count(tag)
    print(tag,'count',n)
    if n<2:bad.append(tag)
for arm in 'BS':
    require(f'H6 captured {arm} ')
    if choices['moe']!='H9':require(f'H10.4 captured {arm} layers=38')
    for op in ('out','qkvz'):
        if choices[op]!='H9':require(f'H10.5 captured {arm} {op} layers=30')
    if not args.startup:require(f'H6 graph selected {arm}')
if bad:raise SystemExit('Missing two-rank evidence for '+str(bad))
print('H10.4/5 graph coverage OK',choices)
