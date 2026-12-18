"""Aggregate completed task/trial blocks so an unfinished run does not skew the comparison."""
from collections import defaultdict
from pathlib import Path
import statistics,json,sys
def table(tag):
    rows=json.loads(Path(__file__).with_name(tag+'.json').read_text())
    key=next(k for k in ('setting','method','flags','mode') if k in rows[0])
    groups=defaultdict(dict)
    for r in rows:
        groups[(r.get('id',0),r['trial'])][r[key]]=r
    width=max(map(len,groups.values()))
    kept=[g for g in groups.values() if len(g)==width]
    print(tag,len(kept),'pairs',key)
    for g in kept:assert len({r['sha256'] for r in g.values()})==1
    for setting in sorted(kept[0]):
        g=[block[setting] for block in kept]
        d=sum(r['output_tokens']-1 for r in g)
        rate=d*1000/sum(r['decode_ms'] for r in g)
        speeds=[r['decode_tps'] for r in g]
        pp=sum(r['input_tokens']-r['cached'] for r in g)*1000/sum(r['ttft_ms'] for r in g)
        missed=statistics.mean(r.get('miss',(r.get('stats') or [0])[0]) for r in g)
        print(setting,len(g),round(pp),round(rate,2),round(min(speeds),2),sum(x>=100 for x in speeds),round(missed),round(d/sum(r['windows'] for r in g),3))
if __name__=='__main__':
    for name in sys.argv[1:]:table(name)
