import sys,statistics,csv,struct
from pathlib import Path
sys.path.insert(0,'src')
import council
x=list(csv.DictReader(open('data/graph.csv')))
with open('data/micro.csv','w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow('size median_us p95_us switches winners replacements'.split())
    for n in (0,1,*council.SIZES):
        ms=sorted(float(r['us']) for r in x if int(r['size'])==n)
        assert len(ms)==41
        info={}
        if n>1:
            data=Path(f'lab/last{n}').read_bytes()
            end=max(sum(struct.unpack_from('<ii',data,off)) for off in range(0,council.SIZE,council.RECORD))
            state=council.select(data,end+1)
            info=council.describe(state)
            assert info['seen']==256 and info['experts']==n
        w.writerow([n,ms[20],ms[38],*[info.get(k,'') for k in ('switches','winners','replacements')]])
        print(n,ms[20],ms[38],info)
