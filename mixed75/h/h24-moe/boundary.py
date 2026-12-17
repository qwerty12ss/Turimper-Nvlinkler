"""Last valid chunk (same prefix) vs APC. Compare logical state, including active index pages."""
import os,sys,collections,csv
from pathlib import Path
from states import read,cat
raw=Path(os.environ['Y'])/'raw'
def end(tag):
    rows=read(tag)
    assert rows[-1].get('done') and all('error' not in x for x in rows)
    top=max(v['chunk'] for v in rows)
    return {r['key']:r for r in rows if r['chunk']==top and 'key'in r}
def diff(a,b):
    rsp=[]
    for rank in [0,1]:
        u,v=(end(p/f'states{rank}.jsonl') for p in (a,b))
        assert u.keys()==v.keys()
        s=collections.defaultdict(lambda:[0,0,0,0])
        for k,r in u.items():
            w=v[k]
            st=s[cat(k)];st[0]+=1
            if (r['dtype'],r['shape'])!=(w['dtype'],w['shape']):st[1]+=1;continue
            st[2]+=r['size']
            st[3]+=int(r['sha']!=w['sha'])
        rsp.extend([[a.name,b.name,rank,k,*c] for k,c in s.items()])
        print(a.name,rank,len(u),{k:v for k,v in s.items() if v[1] or v[3]})
    return rsp
if __name__=='__main__':
    rows=[]
    for tag in sys.argv[1:]:
        a,b=sorted(raw.glob(tag+'-0*'))
        rows+=diff(a,b)
    with open('data/boundary.csv','w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['cold','warm','rank','field','tensors','different_shape','comparable_bytes','different_hash']);out.writerows(rows)
