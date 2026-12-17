"""Preserve coverage and uncertainty for all samples, including unusable ones."""
import csv,sys
from pathlib import Path
from statistics import median
root,out=map(Path,sys.argv[1:])
def save(name,series):
    with (out/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=series[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(series)
preserve=('tag mode gpu cached uncached phase begin end ms usable samples coverage_pct '
          'error_bound_us median_period_us max_period_us gr sm_active sm_issue tensor_or_fp16 '
          'warps dram_read dram_write dram_sum nv_rx_req nv_rx_res nv_tx_req nv_tx_res pcie_rx pcie_tx').split()
data=[]
for run in ('hardware512','meter128','meter256','meter512','repeat512','steady512'):
    p=root/'metrics'/run
    if not (p/'phases.csv').exists():continue
    for level in ('phases','subphases'):
        for r in csv.DictReader((p/(level+'.csv')).open()):
            data.append(dict(run=('cold512' if run=='repeat512' and r['cached']=='0' else run),level=level,freq=(p/'frequency').read_text().strip(),
                        **{key:r.get(key,'') for key in preserve}))
save('hardware',data)
aggregate=[]
for run,level,mode,phase in dict.fromkeys((r['run'],r['level'],r['mode'],r['phase']) for r in data):
    sample=[r for r in data if (run,level,mode,phase)==(r['run'],r['level'],r['mode'],r['phase'])
            and r['usable']=='True']
    if not sample:continue
    d=dict(run=run,level=level,mode=mode,phase=phase,ranks=len({r['gpu'] for r in sample}),n=len(sample))
    for k in ['ms','coverage_pct',*preserve[preserve.index('gr'):]]:
        d[k]=round(median(float(r[k]) for r in sample),4)
    aggregate.append(d)
save('hardware_median',aggregate)
