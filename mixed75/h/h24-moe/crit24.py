from pathlib import Path
import numpy as np,csv,os
def path(m,r):
    p,=(Path(os.environ['Y'])/'raw').glob(f'links14k128m{m}*tp{r}*.tsv')
    with p.open() as f:
        next(f)
        table={int(a['id']):a for a in csv.DictReader(f,delimiter='\t')}
    ev=np.loadtxt(p.with_suffix('.events'),dtype='i8')
    data=[]
    for op in ('512ELj2048','2048ELj256'):
        def select(n):
            sel=[i for i,t in table.items() if 'humming' in t['kernel'] and f'Lj{op}EES1_ILj{n}E' in t['kernel'] and int(t['calls'])==1120]
            a=ev[np.isin(ev[:,0],sel)]
            return a[np.argsort(a[:,1]),1:]
        a=select(64);b=select(32)
        assert len(a)==1120
        start,end=a.T
        if len(b):
            start=np.minimum(start,b[:,0]);end=np.maximum(end,b[:,1])
        data.append((end-start).reshape(28,40)/1000)
    return np.array(data)
d={m:np.maximum(path(m,0),path(m,1)) for m in [18171,24001,24007,24013]}
for m in d:
    print('max rank ms',m,d[m].sum((1,2))/1e3)
    if m==18171:continue
    for op in range(2):
        x=d[18171][op]-d[m][op]
        mask=x[:14].mean(0)>20
        print(m,op,'layers',np.where(mask)[0],'test savings ms',x[14:,mask].sum()/1000)
        print(x.mean(0).round().astype(int))
