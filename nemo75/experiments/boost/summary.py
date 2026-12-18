"""Aggregate throughput as generated IDs divided by decode wall time."""
import json
from pathlib import Path
from collections import defaultdict
lab=Path(__file__).parent.resolve()
def group(name,*fields):
    src=lab/(name+'.json')
    if not src.is_file():return
    rows=json.loads(src.read_text())
    if isinstance(rows,dict):rows=rows['rows']
    by=defaultdict(list)
    for r in rows:
        by[tuple(r.get(f) for f in fields)].append(r)
    print(name,fields)
    data=[]
    for k,rr in sorted(by.items()):
        n=len(rr)
        tokens=sum(r['output_tokens']-1 for r in rr)
        def total(key):return sum(r.get(key,0) for r in rr)
        result=dict(zip(fields,k))
        result.update(
            calls=n,tokens=tokens,
            tps=round(tokens*1000/total('decode_ms'),3),
            expert_hit=round(total('expert_hits')*100/max(1,total('expert_requests')),3),
            accepted=round(total('accepted')*100/max(1,total('proposals')),3),
            ms=round(sum(r.get('windows',0)*r.get('mtp_window_ms',0) for r in rr)/max(total('windows'),1),4),
        )
        print(*result.values())
        data.append(result)
    return data
if __name__=='__main__':
    data={}
    for name,fields in [
        ('compare_long',('mask','mtp_depth')),
        ('compare_slots',('slots','mtp_depth')),
        ('shifted',('d','slots','mtp_depth')),
        ('suite_short',('mtp_depth','mtp_policy')),
        ('suite_long',('mtp_depth','mtp_policy')),
    ]:
        data[name]=group(name,*fields)
    (lab/'summary.json').write_text(json.dumps(data,indent=2))
