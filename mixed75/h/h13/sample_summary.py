"""Aggregate per-request Nsight Systems counters only for the paired measurable windows."""
import csv,statistics as st
from pathlib import Path
from tables import save
H=Path(__file__).resolve().parent
def read(n):
    rows=[]
    for f in sorted((H/'metrics').glob('met128*/'+n+'.csv')):
        for r in csv.DictReader(f.open()):
            r['series']=f.parent.name
            rows.append(r)
    return rows
fields=['ms','sm_active','sm_issue','tensor_or_fp16','dram_sum','pcie_rx','nv_rx_req','nv_rx_res','nv_tx_req','nv_tx_res']
rows=read('phases')+read('subphases')
out=[]
for mode in ('0','4'):
    for phase in dict.fromkeys(r['phase'] for r in rows):
        src=[r for r in rows if r['phase']==phase and r['mode']==mode and r['usable']=='True']
        if not src:continue
        for g in ['both','3','4']:
            data=[r for r in src if g=='both' or r['gpu']==g]
            if not data:continue
            val=dict(mode=mode,gpu=g,phase=phase,n=len(data),**{k:round(st.median(float(r[k]) for r in data),3) for k in fields})
            out.append(val)
            if g=='both':print(*list(val.values())[:10])
save(H/'tables/counters.csv',out)
