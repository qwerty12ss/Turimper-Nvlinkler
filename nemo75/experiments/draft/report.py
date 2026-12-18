from pathlib import Path
import sys,json
from collections import defaultdict
from statistics import mean,harmonic_mean

def report(tag):
    rows=json.loads(Path(__file__).with_name(tag+'.json').read_text())
    groups=defaultdict(list)
    for row in rows:
        if 'decode_tps' in row:
            groups[(row['mode'],)].append(row)
        else:
            assert row['cold']['sha256']==row['warm']['sha256']
            for side in ('cold','warm'):
                groups[(row['boost'],row['weight'],row['period'],side)].append(row[side])
    for key,g in sorted(groups.items()):
        rate=[v['decode_tps'] for v in g]
        pp=sum(x['input_tokens']-x['cached'] for x in g)*1000/sum(x['ttft_ms'] for x in g)
        tg=sum(x['output_tokens']-1 for x in g)*1000/sum(x['decode_ms'] for x in g)
        print(*key,len(g),round(pp),round(tg,2),round(min(rate),2),sum(x>=100 for x in rate),round(mean(v['stats'][0] for v in g)),round(mean(v.get('promoted',0) for v in g)))
if __name__=='__main__':
    for name in sys.argv[1:]:report(name)
