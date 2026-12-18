import os,json
from collections import Counter
from pathlib import Path
src=Path(os.environ.get("TURIMPER_STATE",Path.home()/'.local/state/nemo75'))/'sprint'
for tag in ['decode_short','decode_long','prefill_short']:
    events=json.loads((src/(tag+'.json')).read_text())
    t=json.loads(Path(__file__).with_name(tag+'.json').read_text())[0]['windows']
    out=[]
    for d in [0,1,-1]:
        gaps=Counter()
        prev=None
        edge=0
        for name,rank,a,b in sorted(events,key=lambda e:e[2]):
            if rank!=d and d!=-1:continue
            k=name.split('(')[0].split('void ')[-1]
            if prev and edge<a:gaps[(prev,k)]+=(a-edge)/1000/t
            if b>edge:
                edge=b
                prev=k
        out.append(dict(gpu=d,total_gap_ms=sum(gaps.values()),edges=[(*k,v) for k,v in gaps.most_common(24)]))
        if d==-1 or d==0:print(tag,d,round(sum(gaps.values()),2),[(k[0][:20],k[1][:20],round(v,3)) for k,v in gaps.most_common(5)])
    Path(__file__).with_name(tag+'_gaps.json').write_text(json.dumps(out,indent=2))
