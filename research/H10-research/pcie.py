"""CPU: matched windows with adequate hardware coverage and time segments outside the decode markers."""
import csv,os
from pathlib import Path
import numpy as np
p=Path(os.environ['TRACE9'])
d=Path(os.environ['H9'])/'results/profile'
def read(f):return list(csv.DictReader(open(f)))
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
stat=[];bg=[]
for k in [128,256,512]:
    for g in [3,4]:
        dec=[i for i in read(d/f'steps{k}.csv') if i['gpu']==str(g) and i['phase']=='dec']
        for coverage in [70,85,95]:
            good=[q for q in dec if float(q['hw_coverage_pct'])>=coverage]
            t=np.array([[float(r[c]) for r in good] for c in ('PCIe RX Throughput [Throughput %]','ms','TP','cache')])
            v=t[0];corr=np.corrcoef(t)[0]
            stat.append(dict(k=k,gpu=g,min_coverage=coverage,n=len(v),all=len(dec),median_rx=round(np.median(v),5),
                             p90_rx=round(np.percentile(v,90),5),r_ms=round(corr[1],5),r_tp=round(corr[2],5),r_cache=round(corr[3],5)))
        ph,=[q for q in read(p/f'phases{k}.csv') if q['gpu']==str(g) and q['phase']=='dec']
        start,end=int(ph['start_ns']),int(ph['stop_ns'])
        with np.load(p/f'metrics{k}-{g-3}.npz') as ar:
            ts=ar['time_ns']; cols=ar['metrics']
            assert 'PCIe RX' in cols[32] and 'PCIe TX' in cols[33]
            a=ar['raw'][:,[2,7,9,22,32,33]]
        for tag,i,j in [('last_pp',start-2*10**9,start),('decode',start,end),('post_0_1',end,end+10**9),('post_1_3',end+10**9,end+3*10**9),('post_3_8',end+3*10**9,end+8*10**9)]:
            l,r=np.searchsorted(ts,[i,j]);l=max(1,l)
            if r<=l:continue
            w=np.diff(ts[l-1:r]);ok=(w>0)&(w<500000)
            w[0]=min(w[0],ts[l]-i)
            ok &= w>0
            if not ok.any():continue
            data=np.average(a[l:r][ok],weights=w[ok],axis=0)
            bg.append(dict(k=k,gpu=g,section=tag,coverage_pct=round(100*w[ok].sum()/(j-i),3),
                           **{key:round(v,4) for key,v in zip(['gr','sm','tensor_fp16','dram_read','pcie_rx','pcie_tx'],data)}))
save('pcie_corr.csv',stat);save('pcie_segments.csv',bg)
