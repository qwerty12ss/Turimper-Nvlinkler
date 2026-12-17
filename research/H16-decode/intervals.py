import os, csv, re, numpy as np
from pathlib import Path
from collections import Counter,defaultdict
L=Path(os.environ['L'])
raw=Path((L/'trace-path').read_text().strip())
def save(f,rows):
    with open(f,'w') as w:
        c=csv.DictWriter(w,fieldnames=rows[0].keys(),lineterminator='\n');c.writeheader();c.writerows(rows)
def analyze(file):
    lines=file.read_text().splitlines()
    for k in ('dropped','invalid','boundary_excluded','alloc_fail_process'):
        assert re.search(r'\b'+k+r'=0\b',lines[0])
    table={int(r['id']):r for r in csv.DictReader(lines[1:],delimiter='\t')}
    e=np.loadtxt(file.with_suffix('.events'),dtype='i8')
    e=e[np.argsort(e[:,1],kind='stable')]
    assert sum(int(x['calls']) for x in table.values())==len(e)
    def starts(pattern,col=1):
        return e[np.isin(e[:,0],[k for k,x in table.items() if pattern in x['kernel']]),col]
    b=starts('sm75tree5build',2)
    a=starts('_prepare_dflash_inputs_kernel')
    a=a[(a>b[0])&(a<b[-1])][1:]
    b=b[1:]
    n=len(b)-1
    assert len(a)==n
    t=e[(e[:,1]>=b[0])&(e[:,1]<b[-1])]
    ws=np.searchsorted(b,t[:,1],side='right')-1
    in_draft=t[:,1]>=a[ws]
    elapsed=(b[-1]-b[0])/n/1000
    start=b[0]
    end=b[-1]
    events=[]; names={};sums=Counter();calls=Counter()
    for (i,u,v),d in zip(t,in_draft):
        i=int(i)
        r=table[i]
        g=tuple(int(r['grid_'+x]) for x in 'xyz')
        v=min(end,v)
        name=r['kernel']
        key=('D' if d else 'V',i)
        names[key]=name,g
        events.extend([(int(u),1,key),(int(v),-1,key)])
        sums[key]+=v-u
        calls[key]+=1
    return n,elapsed,start,end,events,names,sums,calls
if __name__=='__main__':
    n,elapsed,start,end,events,names,sums,calls=analyze(next(raw.glob('links14confirm512-001-fox-18-tp0-*.tsv')))
    for key,value in sums.most_common(54):
        print('%s%3d %5.0f %4.1f %-12s '%(*key,value/n/1000,calls[key]/n,'x'.join(map(str,names[key][1]))),names[key][0][:46])
