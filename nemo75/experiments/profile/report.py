"""Weighted end-to-end throughput, exclude the first decode token per request."""
from collections import defaultdict
from pathlib import Path
import json
import sys
def summary(path):
    results=json.loads(path.read_text())
    groups=defaultdict(list)
    for row in results:
        assert len({r['sha256'] for r in row.values() if isinstance(r,dict) and 'sha256' in r})==1
        for key in ('cold','warm','direct'):
            if key not in row:continue
            r=row[key]
            groups[(row.get('adaptive'),r['input_tokens'] if r['input_tokens']>=1024 else 'short',key)].append(r)
    for name,g in groups.items():
        speed=[r['decode_tps'] for r in g]
        pp=sum(r['input_tokens']-r['cached'] for r in g)*1000/sum(r['ttft_ms'] for r in g)
        tg=sum(r['output_tokens']-1 for r in g)*1000/sum(r['decode_ms'] for r in g)
        print(name,len(g),round(pp,1),round(tg,2),(min(speed),max(speed)),sum(v>=100 for v in speed))
if __name__=='__main__':
    for name in sys.argv[1:]:summary(Path(__file__).with_name(name+'.json'))
