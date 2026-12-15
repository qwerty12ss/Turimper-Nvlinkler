"""Convert CUPTI/Nsight postprocessing output to shareable window and stage tables.

Usage: python export.py TRACE_DIR OUTPUT_DIR 128 256 512
Input files come from stages.py, hardware.py, within.py and more.py.
"""
import csv
from pathlib import Path
import sys
import numpy as np

def load(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))

def save(path,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as dst:
        writer=csv.DictWriter(dst,fieldnames=cols,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def export(src,out,k):
    out.mkdir(exist_ok=True,parents=True)
    for name in ('kernels','kernel_stages','regions','within'):
        save(out/f'{name}{k}.csv',load(src/f'{name}{k}.csv'))
    phases=load(src/f'phases{k}.csv')
    steps=load(src/f'steps{k}.csv')
    hw=load(src/f'hw{k}.csv')
    thermal=load(src/'thermal.csv')
    sensors=[]
    for rank in [0,1]:
        gpu=str(3+rank)
        data=np.load(src/f'metrics{k}-{rank}.npz')
        t=data['time_ns']
        raw=data['raw']
        names=data['metrics']
        assert len(names)==36 and len(raw)==len(t)
        start=min(int(row['start_ns']) for row in phases if row['gpu']==gpu)
        for group in [phases,steps]:
            for row in group:
                if row['gpu']!=gpu:
                    continue
                a,b=int(row.pop('start_ns')),int(row.pop('stop_ns'))
                row['begin_rel_ms']=round((a-start)/1e6,6)
                row['end_rel_ms']=round((b-start)/1e6,6)
                # Only samples whose entire interval falls within this step.
                i,j=np.searchsorted(t,[a,b],side='left')
                j=min(j,len(t))
                if i>=j-1:
                    row['hw_samples']=0
                    row['hw_coverage_pct']=0
                    continue
                dt=np.diff(t[i:j])
                ok=(dt>0)&(dt<500000)
                w=dt[ok]
                row['hw_samples']=len(w)
                row['hw_coverage_pct']=round(w.sum()*100/(b-a),3)
                row['hw_largest_interval_us']=round(dt.max()/1000,3)
                if len(w):
                    vals=raw[i+1:j][ok].astype(float)
                    avg=np.average(vals,weights=w,axis=0)
                    for key,x in zip(names,avg):
                        if 'Throughput %' not in key:
                            continue
                        row[key]=round(x,4)
                if group is phases:
                    for m in thermal:
                        moment=int(float(m['ts'])*1e9)
                        if m['card']==gpu and a<=moment<b:
                            sensors.append(dict(k=k,phase=row['phase'],relative_ms=round((moment-start)/1e6,3),
                                           **{key:val for key,val in m.items() if key not in ('ts','energy_mJ','sensors')}))
    save(out/f'phases{k}.csv',phases)
    save(out/f'steps{k}.csv',steps)
    save(out/f'thermal{k}.csv',sensors)
    for m in hw:
        m['max_kept_interval_us']=m.pop('max_gap_us')
    save(out/f'hw{k}.csv',hw)

if __name__=='__main__':
    for k in sys.argv[3:]:
        export(Path(sys.argv[1]),Path(sys.argv[2]),int(k))
