from pathlib import Path
import csv,os,json,sys,statistics as st,collections
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from audit12 import series,join
data=collections.defaultdict(list)
bus=Path(os.environ['lab'])/'bus.csv'
with bus.open() as f:
    for s in csv.DictReader(f):
        if s['tag'].startswith(('mini-r6-','mini-h10-','mini-h11k-','mini-r5-')):
            data[s['tag']].append(tuple(float(s[k]) for k in ('epoch','gpu','rx_KBs','tx_KBs','power_W','sm_MHz','gen','lanes')))
ss=series('r6','tree screen transfer edit mixed lex-ab lex-c lex-more lex-edit lex-mixed oa ob oc ox validation completion holdout')
ss5=series('r5','tree screen transfer edit')
names={'H10':(['h10-short'],'base'),'H11K':(['h11k-all','h11k-extra'],'base'),'R5':(ss5,'p38_r4z0a'),'R6-base':(ss,'base'),'R6':(ss,'p138')}
def stats(r,thr):
    tag='mini-'+r['name']+'-'+str(r['idx'])
    bus=np.array(data[tag])
    t,g,rx,tx,p,f,gen,lanes=bus.T
    z=t-t[0];pp=r['prefill_s'];tt=r['ttft_s'];dt=r['decode_s'];end=r['time']
    high=(rx>thr*1.e6)&(z>.28)&(z<1.8)
    if not np.any(high):return {}
    # Use only the first burst. Exclude samples from the second burst near TTFT.
    i=np.where(high)[0]
    gaps=np.flatnonzero(np.diff(z[i])>.43)
    if len(gaps):i=i[:gaps[0]+1]
    a,b=i[0],i[-1]
    start=(z[a-1]+z[a])/2; stop=(z[b]+z[b+1])/2
    out=dict(ttft=tt*1e3,prefill=pp*1e3,residual=(tt-pp)*1e3,span=(stop-start)*1000,onset=start*1000,offset=stop*1000,
             phase=(stop-start)/pp,nsamples=len(i),endoff=(end-t[0]-tt-dt)*1000,after=(end-dt-t[0]-stop)*1000,ms_gap=np.median(np.diff(z[i]))*1000)
    for k in (3,4):
        sel=i[g[i]==k]
        if len(sel):
            out['rx'+str(k)]=np.median(rx[sel])/1e6
            out['watts'+str(k)]=np.median(p[sel])
            out['clocks'+str(k)]=np.median(f[sel])
    return out
def load(thr):
    tables={}
    for name,(s,v) in names.items():
        rows=join.table(s)[v]
        x={}
        for q,j in rows.items():
            ds=[stats(r,thr) for r in j]
            x[q]={k:st.mean([r[k] for r in ds if k in r]) for k in ds[0]}
        tables[name]=x
    return tables
if __name__=='__main__':
    for threshold in [7,9,11]:
        m=load(threshold)
        print(threshold)
        fields='prefill ttft span onset offset after endoff ms_gap nsamples rx3 rx4 watts3 watts4 clocks3 clocks4'.split()
        print(' '.join(fields))
        for k,r in m.items():
            print(k,len(r),*[round(st.mean([a[u] for a in r.values() if u in a]),2) for u in fields])
        for k in ('H11K','R6'):
            rows=m[k]
            pp=np.array([rows[i]['prefill']-m['H10'][i]['prefill'] for i in rows])
            print(k,'Δpp p10,50,90',np.round(np.percentile(pp,[10,50,90]),2),'corr',[(x,round(st.correlation(pp,[rows[i][x]-m['H10'][i][x] for i in rows]),2)) for x in ('span','onset','after','rx3','rx4','ms_gap')])
