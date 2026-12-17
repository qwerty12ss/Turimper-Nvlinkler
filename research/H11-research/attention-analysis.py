"""CPU checks for H11. Inputs are archived local measurements only. No engine import."""
from pathlib import Path
import csv, re
import numpy as np
out = Path(__file__).resolve().parent
perf = out.parent / 'qwen4-35b-sm75-tp2-20261204/performance'
profile = perf / 'tp2-H9-profile-1215'
combo = perf / 'tp2-H10-combo-1215/tables'
def read(f):
    with open(f) as fd: return list(csv.DictReader(fd))
def csvfile(name,rows):
    with open(out / ('attention-'+name+'.csv'),'w') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def measure(k,r):
    # Within each rank, remove every sample that touches an NCCL kernel,
    # even partially, including a safety margin on both sides. Repeat with
    # QSA-only collectives, and with progressively longer exclusion margins.
    src,=(profile/'traces').glob(f'full{k}-tp{r}-*.tsv')
    offset=int(re.search(r'cupti_start_ns=(\d+)',src.read_text().splitlines()[0])[1])
    ids,a,b=np.loadtxt(src.with_suffix('.events'),dtype='i8').T
    ph,=[v for v in read(profile/f'phases{k}.csv') if int(v['gpu'])==r+3 and v['phase']=='dec']
    L,R=int(ph['start_ns']),int(ph['stop_ns'])
    ix=(a>=L-offset)&(a<R-offset)
    ids,a,b=ids[ix],a[ix]+offset,b[ix]+offset
    with np.load(profile/f'metrics{k}-{r}.npz') as ar:
        t=ar['time_ns']
        left,right=np.searchsorted(t,[L,R])
        left=max(1,left)
        u,t=t[left-1:right-1],t[left:right]
        assert 'PCIe RX' in ar['metrics'][32]
        samples=ar['raw'][left:right,32:36]
    dt=t-u
    good=(u>=L)&(dt>0)&(dt<=500000)
    groups=read(profile/f'kernel_stages{k}.csv')
    for section in ['nccl','qsa_ag']:
        g=[row for row in groups if int(row['gpu'])==r+3 and row['phase']=='dec' and 'nccl' in row['name'] and (section=='nccl' or (row['region']=='QSA' and 'AllGather' in row['name']))]
        if not g:continue
        hit=np.isin(ids,[int(v['kernel_id']) for v in g])
        assert sum(int(x['calls']) for x in g)==int(hit.sum())
        assert np.min(a[hit])>=L
        starts=np.sort(a[hit])
        stops=np.sort(b[hit])
        for guard in [-1,0,50,250,500,1000,1500]:
            # Endpoints touching the edge are excluded conservatively.
            mask=good.copy()
            if guard>=0:
                mask &= np.searchsorted(starts,t+guard*1000,'right') == np.searchsorted(stops,u-guard*1000,'left')
            if not np.any(mask): continue
            rx,tx=np.average(samples[mask,:2],axis=0,weights=dt[mask])
            yield dict(k=k,gpu=r+3,excluded=section,guard_us=guard,samples=mask.sum(),profile_decode_ms=round((R-L)/1e6,4),
                       excluded_kernels=hit.sum(),excluded_kernels_sum_ms=round((b[hit]-a[hit]).sum()/1e6,4),
                       valid_ms=round(dt[mask].sum()/1e6,4),coverage_pct=round(100*dt[mask].sum()/(R-L),3),
                       rx_pct=round(rx,3),tx_pct=round(tx,3),bar1_reads=int(samples[mask,2].sum()),bar1_writes=int(samples[mask,3].sum()))
def compare():
    cold=read(combo/'cold.csv')
    tele=read(combo/'telemetry.csv')
    for k in ('128','256','512'):
        for rank in ('0','1'):
            for tag in ('H9','H10'):
                group=[v for v in tele if (v['tag'],v['device'],v['k'],v['stage'])==(tag,rank,k,'decode')]
                assert len(group)==9
                values=[]
                for v in group:
                    run,=[j for j in cold if all(j[f]==v[f] for f in ('k','task','rep','tag'))]
                    values.append([float(v['rx_MBs']),float(v['tx_MBs']),float(run['window_ms'])])
                rx,tx,window=np.array(values).T
                # NVML reports KB/s, combo labels KB/s / 1000 as MB/s.
                data=rx*window/1000
                yield dict(k=k,rank=rank,tag=tag,n=len(rx),min_rx_MBs=round(rx.min(),3),
                           median_rx_MBs=round(np.median(rx),3),max_rx_MBs=round(rx.max(),3),
                           median_tx_MBs=round(np.median(tx),3),
                           median_rx_MB_window=round(np.median(data),4),median_tx_MB_window=round(np.median(tx*window/1000),4))
def effects():
    sums=read(combo/'overall.csv')
    for k in (128,256,512):
        v,=[r for r in sums if r['group']==str(k) and r['tag']=='H10']
        win,pp,dec=map(float,(v['window'],v['pp'],v['decode']))
        for us in (10,25,50,75,100,150,200,300):
            yield dict(k=k,window=win,decode=dec,assumed_us=us,projected_dec=round(dec*win/(win-us/1000),4),
                       delta_pct=round(100*us/(1000*win-us),4),saved_decode_s_at_10K=round(10000/dec*(us/1000)/win,4))
if __name__=='__main__':
    csvfile('bus',list(compare()))
    csvfile('sensitivity',list(effects()))
    csvfile('exclusion',[m for k in (128,256,512) for r in range(2) for m in measure(k,r)])
