"""Weighted rates for paired real decoding experiments, retaining only completed blocks."""
from pathlib import Path
from statistics import mean
import json,sys
def compare(path):
    rows=json.loads(path.read_text())
    pair={}
    for x in rows:
        a,b=x['cold'],x['warm']
        k=x['id'],x['trial']
        assert a['sha256']==b['sha256']
        pair.setdefault(k,{})[x['setting']]=x
    width=max(map(len,pair.values()))
    kept=[b for b in pair.values() if len(b)==width]
    assert all(len({x['cold']['sha256'] for x in b.values()})==1 for b in kept)
    print(path.stem,len(kept),'pairs')
    for s in sorted(kept[0]):
        g=[b[s] for b in kept]
        print(s,end=' ')
        for key in ('cold','warm'):
            r=[item[key] for item in g]
            pp=1000*sum(z['input_tokens']-z['cached'] for z in r)/sum(z['ttft_ms'] for z in r)
            tg=1000*sum(z['output_tokens']-1 for z in r)/sum(z['decode_ms'] for z in r)
            print(round(pp),round(tg,2),min(z['decode_tps'] for z in r),round(mean(z['stats'][0] for z in r)),
                  min(d['free'] for z in r for d in z['mem']),end='    ')
        print()
for filename in sys.argv[1:]:compare(Path(filename))
