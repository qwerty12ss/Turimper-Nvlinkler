"""Compare the same resize cases, irrespective of interleaving."""
import json
from pathlib import Path
from statistics import median
import sys
a=json.loads(Path(__file__).with_name((sys.argv[1] if len(sys.argv)>1 else 'deferred')+'.json').read_text())
for base,size in sorted(set((r['previous'],r['input_tokens']) for r in a)):
    group=[r for r in a if r['previous']==base and r['input_tokens']==size]
    assert len(set(r['sha256'] for r in group))==1
    print(base,size,len(group),end=' ')
    for mode in (0,1):
        g=[r for r in group if r['delayed']==mode]
        if g:
            t=median(r['ttft_ms'] for r in g)
            print(round(t,2),round(size*1000/t),min(d['free'] for r in g for d in r['mem']),end='   ')
    print()
