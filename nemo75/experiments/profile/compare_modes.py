import json
from pathlib import Path
import sys
import statistics
for tag in sys.argv[1:]:
    rows=json.loads(Path(__file__).with_name(tag+'.json').read_text())
    for n in sorted(set(r['size'] for r in rows)):
        names=sorted(set(r.get('mode',r.get('average')) for r in rows))
        for mode in names:
            g=[r for r in rows if r['size']==n and r.get('mode',r.get('average'))==mode]
            if not g:continue
            val=[r['tps'] for r in g]
            ms=[round(statistics.mean(r.get('ms',{}).get(k,0) for r in g)) for k in ('qkv','gdp','shared','wait')]
            print(n,mode,len(g),round(statistics.harmonic_mean(val)),round(min(val)),round(max(val)),*ms)
