"""Optimistic retention on existing start positions. Does not replay a different policy."""
from collections import defaultdict
from pathlib import Path
import csv,json,sys
root=Path(sys.argv[1]).resolve()
scratch=Path((root/'trace-path').read_text().strip())
out=Path(sys.argv[2])
bins=defaultdict(list)
for k in (256,512):
    for task in ('guide','print','scene'):
        if not (root/f'done-{k}-{task}').exists():continue
        tag=f'H15-{k}-{task}'
        req=json.loads((root/'results'/(tag+'-warm')/'row.json').read_text())
        lengths=(scratch/(tag+'-audit')/'0.lengths').read_bytes()[:int(req['windows'])]
        assert sum(lengths)-len(lengths)==req['accepted']
        cutoff=req['reasoning_tokens']
        pos=1
        prev=None
        for n in lengths:
            end=pos+n
            phase=('reasoning' if end<=cutoff else
                   'content' if pos>=cutoff and end<=req['generated'] else None)
            if phase:
                for group in ('all',tag):
                    bins[group,phase,'any'].append((n,req['window_ms']))
                    if prev and prev[0]==phase:
                        bucket='0-1' if prev[1]<=2 else '2-3' if prev[1]<=4 else '4-7'
                        bins[group,phase,bucket].append((n,req['window_ms']))
            pos=end
            prev=(phase,n)
rows=[]
for (group,phase,last),series in bins.items():
    count=len(series)
    issued=sum(n for n,ms in series)
    us=sum(ms for n,ms in series)*1000/count
    for new_k in (3,4,5,6):
        ideal=sum(min(n,new_k+1) for n,ms in series)
        loss=1-ideal/issued
        rows.append(dict(group=group,phase=phase,previous_accepted=last,
                    windows=count,accepted_pct=round(100*(issued-count)/(7*count),5),
                    k=new_k,kept_at_most=ideal,original_tokens=issued,
                    min_saving_pct=round(100*loss,5),mean_window_us=round(us,3),
                    min_saving_us=round(us*loss,3)))
with out.open('w') as f:
    w=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
