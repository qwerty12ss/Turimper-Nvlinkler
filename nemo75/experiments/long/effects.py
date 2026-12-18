"""Tabulate speed comparisons from long context and small suffix runs."""
import json,sys
from pathlib import Path
from statistics import median
root=Path(__file__).parent
for test in sys.argv[1:]:
    rows=json.loads((root/(test+'.json')).read_text())
    if test.startswith('share'):
        print('rows differing',sum(bool(r['different']) for r in rows))
        for n in sorted(set(r['n'] for r in rows)):
            runs=[r for r in rows if r['n']==n]
            print(n,len(runs),[round(median(r['ttft_ms'] for r in runs if r['mode']==mode),2) for mode in sorted(set(r['mode'] for r in runs))])
        continue
    assert len({r['sha256'] for r in rows})==1
    key='cut' if 'cut' in rows[0] else 'setting'
    for mode in sorted(set(r[key] for r in rows)):
        g=[r for r in rows if r[key]==mode]
        print(test,mode,len(g),round(sum(r['generated']-1 for r in g)/sum(r['seconds'] for r in g),2),
            min(r['tps'] for r in g),[r['windows'] for r in g])
