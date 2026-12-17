"""Read local nsys parquet and align to worker CUDA events, retaining uncertainty bounds."""
from pathlib import Path
import numpy as np
import sys,os,csv,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'H13-lab/metrics/py'))
import duckdb
COL={2:'gr',7:'sm_active',8:'sm_issue',9:'tensor_or_fp16',16:'warps',22:'dram_read',23:'dram_write',
     25:'nv_rx_req',27:'nv_rx_res',29:'nv_tx_req',31:'nv_tx_res',32:'pcie_rx',33:'pcie_tx'}
PAIRS=[('begin','before_prepare','entry'),('before_prepare','prepared','prepare'),('prepared','last_chunk','prefill'),
       ('last_chunk','handoff','handoff'),('handoff','first_id','logits_pick'),('last_chunk','first_id','prefill_to_id'),
       ('begin','first_id','worker_ttft'),('first_id','proposed','first_draft'),('proposed','verified','first_verify'),
       ('first_id','verified','first_window'),('verified','end','decode_steady'),('first_id','end','decode'),
       ('end','unpack','unpack'),('begin','unpack','worker')]
def read(path,r):
    conn=duckdb.connect(config={'threads':1,'memory_limit':'1GB','temp_directory':str(path.parent/'ducktmp')})
    def tab(table):return conn.read_parquet(str(path/(table+'.parquet')))
    epoch=tab('TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    meta=tab('TARGET_INFO_GPU_METRICS').fetchall()
    ids={int(i[0]) for i in meta if (int(i[0])&65535)==r+3}
    assert len(ids)==1,ids
    typ=ids.pop()
    names={int(x[3]):x[4] for x in meta if x[0]==typ}
    assert 'Tensor' in names[9] and 'DRAM' in names[22] and len(names)==36
    data=tab('GPU_METRICS').filter(f'typeId={typ}').project('timestamp,metricId,value').fetchnumpy()
    n=len(names)
    assert (data['metricId'].reshape(-1,n)==np.arange(n)).all()
    times=data['timestamp'][::n].astype('i8')+epoch
    assert len(times)>100 and (data['timestamp'].reshape(-1,n)==data['timestamp'][::n,None]).all()
    x=data['value'].reshape(-1,n)
    order=np.argsort(times,kind='stable')
    conn.close()
    return times[order],x[order],names
def save(path,rows):
    with path.open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        c.writeheader();c.writerows(rows)
def measure(times,x,a,b):
    # A hardware sample describes the interval ending at its timestamp. Do not
    # extrapolate across gaps. Clip both sides at phase boundaries.
    l=max(1,int(np.searchsorted(times,a,side='right')))
    u=min(len(times),int(np.searchsorted(times,b,side='left'))+1)
    if a>=b or l>=u:return dict(samples=0,coverage_pct=0)
    left,right=times[l-1:u-1],times[l:u]
    raw=right-left
    w=np.minimum(right,b)-np.maximum(left,a)
    good=(raw>0)&(raw<(1000000 if os.getenv("H13_FREQ")=="3000" else 500000))&(w>0)
    w=w[good].astype('f8')
    if not len(w):return dict(samples=0,coverage_pct=0)
    obs=x[l:u][good]
    d=dict(samples=len(w),coverage_pct=round(float(w.sum())*100/(b-a),3),
           median_period_us=round(float(np.median(raw[good]))/1000,3),
           max_period_us=round(float(raw.max())/1000,3))
    for col,name in COL.items():
        v=obs[:,col].astype('f8')
        d[name]=round(float(np.average(v,weights=w)),3)
        d[name+'_p95']=round(float(np.percentile(v,95)),3)
    d['dram_sum']=round(d['dram_read']+d['dram_write'],3)
    return d
def analyze(path,input_file,out):
    inputs=[json.loads(line) for line in input_file.read_text().splitlines() if line.strip()]
    assert len(inputs) in (2,4,5,16)
    phases=[];details=[];sync=[]
    for r in (0,1):
        times,x,names=read(path,r)
        gpu=r+3
        # The report and parquet stay in RAM. Retain the physical trace there too.
        np.savez(path.parent/f'metrics15-{r}.npz',time_ns=times,raw=x.astype('u4'),metrics=np.array(list(map(names.get,range(36)))))
        (out/'names.json').write_text(json.dumps(names,indent=2))
        for row in inputs:
            worker=row[f'gpu{r}']
            assert worker['name']==row['tag'] and worker['mode']==2
            ms=worker['ms']
            start=int(worker['worker_epoch_ns'])
            finish=int(worker.get('unpack_sync_epoch_ns',0))
            slack=finish-start-round(ms['unpack']*1e6) if finish else None
            # The first mark is enqueued after start. The last mark completes before
            # finish. Divide bracket slack in half, retaining both endpoints for sensitivity.
            delta=max(0,slack or 0)//2
            origin=start+delta
            meta=dict(tag=row['tag'],mode=row['phase'],gpu=gpu,cached=row.get('cached'),uncached=worker['uncached'],
                      reuse=worker.get('reuse'),origin_ns=origin,error_bound_us=round(delta/1000,3) if finish else '')
            sync.append(dict(**meta,epoch_ns=start,sync_ns=finish,slack_us=slack/1000 if finish else '',
                       request_to_worker_ms=round((start-round(row['t0']*1e9))/1e6,4),
                       trace_lead_ms=(start-int(times[0]))/1e6,trace_tail_ms=(int(times[-1])-origin)/1e6-ms['unpack']))
            if not (times[0]<start<origin+round(ms['unpack']*1e6)<times[-1]):
                print('partial request outside trace',sync[-1],flush=True)
            def phase(begin,end,label):
                a=origin+round(ms[begin]*1e6);b=origin+round(ms[end]*1e6)
                values=measure(times,x,a,b)
                reliable=bool(finish and slack>=-50000 and b-a>=max(1000000,10*delta) and
                              values['samples']>=10 and values['coverage_pct']>=95)
                return dict(**meta,phase=label,begin=begin,end=end,left_ns=a,right_ns=b,
                            ms=round((b-a)/1e6,4),usable=reliable,**values)
            for a,b,tag in PAIRS:
                if a in ms and b in ms:
                    info=phase(a,b,tag)
                    phases.append(info)
                    if tag in ('prepare','prefill','handoff','first_window','decode'):
                        print(row['tag'],gpu,tag,'ms',info['ms'],'SM/TensorFP16/DRAM/PCIeRX',
                              *(info.get(n) for n in ('sm_active','tensor_or_fp16','dram_sum','pcie_rx')),
                              'coverage',info['coverage_pct'],'usable',info['usable'],flush=True)
            for a,b in zip(ms,list(ms)[1:]):
                details.append(phase(a,b,a+'->'+b))
    save(out/'alignment.csv',sync);save(out/'phases.csv',phases);save(out/'subphases.csv',details)
    print('Saved',out,'physical samples at',path.parent)
if __name__=='__main__':
    if sys.argv[1]=='--check':print('CPU parser OK',duckdb.__version__,np.__version__)
    else:analyze(*map(Path,sys.argv[1:]))
