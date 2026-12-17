"""CPU-only analysis. Run from any directory; no CUDA, network or live process access."""
import csv
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=OUT.parent.parent
PROF=BASE/'qwen4-fp8-sm75-tp2/mixed75/h/h9/results/profile'
TRACES=OUT.parent/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H9-profile-1215/traces'

def read(f):
    with open(f) as fd: return list(csv.DictReader(fd))

def write(f, rows):
    with open(OUT/f, "w") as fd:
        wr=csv.DictWriter(fd,fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)

def classify(row):
    name=row["name"]
    if "ipc_tp2_remote_push_kernel" in name: return 'remote_push'
    if 'cross_device_reduce' in name: return 'cross_reduce'
    if 'symmetric_memory::barrier_kernel' in name: return 'qsa_barrier' if row['region']=='QSA' else 'symm_barrier'
    if 'nccl' in name:
        if row["region"]=="QSA" and 'AllGather' in name: return 'qsa_gather'
        return 'nccl_other'
    if row["region"]!="QSA": return 'other'
    if name.startswith('prefill<'): return 'score_pp'
    if name=='select9': return 'select_pp'
    if 'qsa_sparse_paged_gqa_splitk_wmma_kernel' in name: return 'gqa_pp'
    if name.startswith('pagewm<'): return 'score_d'
    if name=='_local_scores': return 'overlay_d'
    if name=='qsa_select_topk_fused_kernel': return 'select_d'
    if name=='m512': return 'merge_d'
    if name=='sm75::coop': return 'gqa_d'
    if name=='_qsa_merge_splitk_kernel': return 'lse_d'
    if name.startswith('cutlass::'):return 'cutlass_qsa'
    if name=='_expand_qsa_indices_kernel': return 'expand'
    return 'qsa_other'

def metrics():
    metrics=[]; grp=[]
    for k in (128,256,512):
        kernels=read(PROF/f'kernel_stages{k}.csv')
        for r in range(2):
            steps=[j for j in read(PROF/f'steps{k}.csv') if int(j['gpu'])==3+r]
            for phase in ('pp','dec'):
                section=[j for j in steps if j['phase']==phase]
                count=1 if phase=='pp' else len(section)
                raw=[x for x in kernels if x['phase']==phase and int(x['gpu'])==3+r and x['marker']=='0']
                for which in sorted(set(map(classify,raw))-{'other'}):
                    sub=[x for x in raw if classify(x)==which]
                    total=sum(float(x['total_ms']) for x in sub)
                    calls=sum(int(x['calls']) for x in sub)
                    metrics.append(dict(k=k,phase=phase,gpu=3+r,group=which,calls=calls/count,ms=round(total/count,6),us_call=round(total*1000/calls,4)))
            for phase in ('pp','dec'):
                section=[j for j in steps if j['phase']==phase]
                parts=np.array_split(section,4)
                for i,chunk in enumerate(parts):
                    grp.append(dict(k=k,phase=phase,gpu=3+r,quartile=i+1,steps=len(chunk),**{label:round(np.mean([float(x[label]) for x in chunk]),5) for label in ('ms','QSA','TP')}))
    write("qsa_kernels.csv",metrics)
    write("qsa_quarters.csv",grp)

def timeline():
    """Union of kernel intervals in the same rank. No inter-rank time assumptions."""
    records=[]
    for k in (128,256,512):
        data=read(PROF/f'kernel_stages{k}.csv')
        for r in range(2):
            src,=TRACES.glob(f'full{k}-tp{r}-*.events')
            events=np.loadtxt(src,dtype='i8')
            events=events[np.argsort(events[:,1],kind='stable')]
            ids,lo,hi=events.T
            rows=[x for x in data if int(x['gpu'])==3+r]
            tick_id,={int(x["kernel_id"]) for x in rows if x['name']=='tag_tick'}
            ticks=np.flatnonzero(ids==tick_id)
            steps=[j for j in read(PROF/f'steps{k}.csv') if int(j['gpu'])==3+r]
            assert len(steps)+1==len(ticks)
            npp=sum(j['phase']=='pp' for j in steps)
            for phase,start,end in [('pp',0,npp),('dec',npp,len(steps))]:
                first,last=ticks[start],ticks[end]
                sub=[x for x in rows if x['phase']==phase]
                assert sum(int(x['calls']) for x in sub)==last-first
                lower=lo[first:last]
                upper=np.minimum(hi[first:last],lo[last])
                selected=ids[first:last]
                dur=(upper-lower)*1e-6
                count=end-start if phase=='dec' else 1
                # Match the H9 tag stack from stages.py, since the same NCCL ID
                # can occur in multiple regions.
                labels={int(x['kernel_id']):x['name'][4:] for x in sub if x['marker']=='1'}
                tagidx=np.flatnonzero(np.isin(selected,list(labels)))
                region='default'
                history=[]
                qsa=[]
                for idx in tagidx:
                    tag=labels[selected[idx]]
                    if tag in ('AR_end0','cacheStart'):
                        history.append(region)
                        region=tag
                    elif tag in ('AR_exit','cacheEnd'):
                        region=history.pop()
                    else: region=tag
                    qsa.append(region=='qsa')
                in_qsa=np.asarray(qsa)[np.searchsorted(tagidx,np.arange(len(selected)),side='right')-1]
                for candidate in ('remote_push','qsa_gather','qsa_barrier','symm_barrier','nccl_other'):
                    found=[x for x in sub if classify(x)==candidate]
                    if not found:continue
                    candidate_ids=sorted(set(int(x['kernel_id']) for x in found))
                    hit=np.isin(selected,candidate_ids)
                    if candidate in ('qsa_gather','qsa_barrier'): hit &= in_qsa
                    elif candidate in ('nccl_other','symm_barrier'): hit &= ~in_qsa
                    assert sum(int(x['calls']) for x in found)==int(hit.sum()),(candidate,k,r,phase)
                    assert abs(dur[hit].sum()-sum(float(x['total_ms']) for x in found))<0.0001
                    # intervals where this collective is the only type of recorded kernel
                    endpoints=np.r_[lower, upper]
                    sort_idx=np.argsort(endpoints,kind='stable')
                    dt=np.diff(endpoints[sort_idx])
                    mask=hit.astype(np.int32)
                    coll=np.cumsum(np.r_[mask,-mask][sort_idx])[:-1]>0
                    others=np.cumsum(np.r_[1-mask,mask-1][sort_idx])[:-1]>0
                    exclusive=dt[coll & ~others].sum()*1e-6
                    union=dt[coll].sum()*1e-6
                    records.append(dict(k=k,phase=phase,gpu=3+r,group=candidate,ms=round(dur[hit].sum()/count,6),union_ms=round(union/count,6),exclusive_ms=round(exclusive/count,6),slowest_1pct_time_share_pct=round(100*np.sort(dur[hit])[-int(np.ceil(hit.sum()*.01)):].sum()/dur[hit].sum(),2),max_us=round(dur[hit].max()*1000,3),p50_us=round(float(np.median(dur[hit]))*1000,3),p95_us=round(float(np.percentile(dur[hit],95))*1000,3)))
    write('qsa_collective.csv', records)

if __name__=='__main__':
    metrics()
    if TRACES.is_dir(): timeline()
