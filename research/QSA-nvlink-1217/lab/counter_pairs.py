"""Reweight exact same-GPU, same-capture pairs during steady decode.
--extract requires the private compressed Nsight samples. Replay is standard library only.
"""
import csv,itertools,sys,math,json
from pathlib import Path
from aggregate import A,load,save
idx={7:'sm_active',8:'sm_issue',9:'tensor_or_fp16',16:'warps',22:'dram_read',23:'dram_write',25:'nv_rx_req',27:'nv_rx_res',29:'nv_tx_req',31:'nv_tx_res',32:'pcie_rx',33:'pcie_tx'}
def groups():
    for k in (64,128,256,512):
        d=A/'data'/('metricsa'+str(k))
        names=json.loads((d/'names.json').read_text())
        assert all('User Data' in names[str(i)] for i in [25,27,29,31])
        data=[r for r in load(d/'phases.csv') if r['phase']=='decode_steady']
        for gpu,(a,b) in itertools.product(('3','4'),('SB','sb')):
            def at(x):
                [r]=[r for r in data if r['mode'][1]==x and r['gpu']==gpu]
                assert r['begin']=='verified' and r['end']=='end' and r['reuse']=='True'
                return r
            yield k,d,gpu,a+b,at(a),at(b)
def paths(k,gpu,arm):
    return A/'data'/f'metricsa{k}'/f'steady-gpu{gpu}-{arm}.csv'
def extract():
    import io,tarfile,numpy as np
    with tarfile.open(A/'private/scratch-a.tar.gz','r:gz') as f:
        for k,d,gpu,pair,rs,rb in groups():
            if rs['usable']!='True' or rb['usable']!='True': continue
            name=Path((d/'ram.path').read_text().strip()).name+f'/metrics15-{int(gpu)-3}.npz'
            raw=np.load(io.BytesIO(f.extractfile(name).read()))
            times,values=raw['time_ns'],raw['raw']
            for row in (rs,rb):
                t=int(row['left_ns']);end=int(row['right_ns'])
                delta=math.ceil(1000*float(row['error_bound_us']))+1
                left=int(np.searchsorted(times,t-delta,side='right'))
                right=int(np.searchsorted(times,end+delta,side='left'))+1
                assert left>=1 and right<=len(times)
                with paths(k,gpu,row['mode'][1]).open('w',newline='') as fp:
                    w=csv.writer(fp,lineterminator='\n')
                    w.writerow(['t_start_ns','t_end_ns',*idx.values()])
                    for j in range(left,right):
                        w.writerow([int(times[j-1])-t,int(times[j])-t,*[int(values[j,col]) for col in idx]])

def bracket(k,gpu,row):
    source=load(paths(k,gpu,row['mode'][1]))
    intervals=[(int(x['t_start_ns']),int(x['t_end_ns'])) for x in source]
    duration=int(row['right_ns'])-int(row['left_ns'])
    delta=math.ceil(1000*float(row['error_bound_us']))+1
    assert intervals[0][0]<=-delta and intervals[-1][1]>=duration+delta
    assert all(0<b-a<1000000 for a,b in intervals)
    assert all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
    # The weighted average is piecewise linear in the time offset. Breakpoints
    # occur when either integration bound coincides with a sample boundary.
    shifts={0,-delta,delta}
    for _,edge in intervals:
        for x in (edge,edge-duration):
            if -delta<=x<=delta:shifts.add(x)
    results={}
    for shift in sorted(shifts):
        weights=[max(0,min(b,duration+shift)-max(a,shift)) for a,b in intervals]
        assert sum(weights)==duration
        results[shift]={name:sum(w*int(v[name]) for v,w in zip(source,weights))/duration for name in idx.values()}
    for key in idx.values():
        assert abs(results[0][key]-float(row[key]))<=.000501,(k,gpu,row['mode'],key,results[0][key],row[key])
    return {key:(results[0][key],min(r[key] for r in results.values()),max(r[key] for r in results.values())) for key in idx.values()}
def main():
    if '--extract' in sys.argv:extract()
    coverage=[];pairs=[]
    for k,d,gpu,pair,rs,rb in groups():
        ok=(rs['usable']==rb['usable']=='True')
        coverage.append(dict(k=k,gpu=gpu,graphs=pair,split_coverage=rs['coverage_pct'],local_coverage=rb['coverage_pct'],matched=ok))
        if not ok:continue
        s,b=bracket(k,gpu,rs),bracket(k,gpu,rb)
        for key in idx.values():
            sv,sl,sh=s[key];bv,bl,bh=b[key]
            pairs.append(dict(k=k,gpu=gpu,graphs=pair,metric=key,split=sv,local=bv,delta_pp=bv-sv,
                              delta_min_timing_pp=bl-sh,delta_max_timing_pp=bh-sl))
            if key in ['dram_read','sm_active','nv_rx_res','nv_tx_res','nv_tx_req','pcie_tx']:
                print(k,gpu,pair,key,*[round(x,4) for x in (sv,bv,bv-sv,bl-sh,bh-sl)])
    assert len(coverage)==16 and sum(r['matched'] for r in coverage)==3
    save('counter_coverage',coverage)
    save('counter_pairs',pairs)
if __name__=='__main__':main()
