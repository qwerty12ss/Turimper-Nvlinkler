from pathlib import Path
import sys,json
from collections import defaultdict
for tag in sys.argv[1:]:
    rows=json.loads(Path(__file__).with_name(tag+'.json').read_text())
    out=defaultdict(list)
    for r in rows:out[r["size"],r['fraction'],r["slices"],r["mode"]].append(r)
    for k,g in sorted(out.items()):
        avg=lambda f: sum(f(r) for r in g)/len(g)
        print(*k,len(g),round(k[0]/avg(lambda r:r['seconds'])),*(round(avg(lambda r:r['ms'][key])) for key in ('peer_end','local_end','wait','qkv','shared')))
