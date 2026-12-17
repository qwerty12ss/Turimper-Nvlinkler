import os,csv,sys,collections
from pathlib import Path
base=Path(os.environ['Y'])/'raw'
for f in sorted(base.glob('links*tp*-*.tsv')):
    rows={int(x['id']):x for x in csv.DictReader(f.read_text().splitlines()[1:],delimiter='\t')}
    ev=sorted([list(map(int,l.split())) for l in f.with_suffix('.events').read_text().splitlines()],key=lambda x:x[1])
    ids=[i for i,(k,a,b) in enumerate(ev) if 'scan4608' in rows[k]['kernel']]
    if not ids:continue
    print(f.name)
    gaps=collections.Counter();cnt=collections.Counter()
    end=0
    for j in range(ids[0],ids[-1]+1):
        key,a,b=ev[j]
        if a>end and end>0:
            gaps[last,key]+=a-end
            cnt[last,key]+=1
        if b>end:end=b;last=key
    for (p,n),d in gaps.most_common(6):
        print('%6.1f'%(d/1e6),cnt[p,n],rows[p]['kernel'][:27],rows[n]['kernel'][:27])
