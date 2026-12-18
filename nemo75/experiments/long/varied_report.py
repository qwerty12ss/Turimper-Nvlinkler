"""Averages weighted by tokens. A keyword test measures retrieval, not general quality."""
from pathlib import Path
import json,sys,statistics
root=Path(__file__).parent
for name in sys.argv[1:]:
    rows=json.loads((root/(name+'.json')).read_text())
    for n in sorted(set(r['length'] for r in rows)):
        group=[r for r in rows if r['length']==n]
        for item in group:
            assert len({r['sha256'] for r in item.values() if isinstance(r,dict) and 'sha256' in r})==1
        for mode in ('cold','warm','direct'):
            g=[r[mode] for r in group if mode in r]
            if not g:continue
            pp=1000*sum(r['input_tokens']-r['cached'] for r in g)/sum(r['ttft_ms'] for r in g)
            tg=1000*sum(r['output_tokens']-1 for r in g)/sum(r['decode_ms'] for r in g)
            print(n,mode,len(g),round(pp),round(statistics.median(r['ttft_ms'] for r in g),2),
                  round(tg,2),min(r['decode_tps'] for r in g),sum(r['decode_tps']>=100 for r in g),
                  sum(r['keyword'] for r in g),min(d['free'] for r in g for d in r['mem']))
