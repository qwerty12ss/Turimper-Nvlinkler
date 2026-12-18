from pathlib import Path
from collections import Counter
import json
root = Path.home()/'.local/state/nemo75/prof'
out = {}
for tag in ['input','out']:
    rows=json.loads((root/(tag+'.json')).read_text())
    out[tag] = {}
    t1 = min(t for n,d,t,u in rows);t2=max(u for n,d,t,u in rows)
    out[tag]['wall_ms']=(t2-t1)/20000
    for rank in [0,1]:
        count=Counter()
        span=0
        last=0
        for n,d,t,u in sorted(rows,key=lambda a:a[2]):
            if d!=rank:continue
            base=n.split("(")[0].split("<")[0].removeprefix('void ')
            count[base]+=(u-t)/20000
            span+=max(0,u-max(last,t))
            last=max(last,u)
        out[tag][rank]=dict(active_ms=span/20000,ms=dict(count.most_common()))
        print(tag,rank, round(out[tag]['wall_ms'],2),round(span/20000,2),[(k,round(v,3)) for k,v in count.most_common(6)])
Path(__file__).with_name('stages.json').write_text(json.dumps(out,indent=2))
