"""Approximation using H9 kernel times. No predictions based on external hardware."""
import math
from qsa_metrics import read,write,OUT
rows=read(OUT/'qsa_kernels.csv')
out=[]
for k in [128,256,512]:
    def get(group,gpu=None):
        vals=[float(x['ms']) for x in rows if int(x['k'])==k and x['group']==group and (gpu is None or int(x['gpu'])==gpu)]
        return sum(vals)/len(vals)
    a,b=[get('score_pp',i)+get('select_pp',i) for i in [3,4]]
    # balanced PP service when time scales linearly with number of rows 
    n=k*1024
    pairs=n*n*10/16 # continuous triangular, compression 4, TP2, 10 layers
    scores=get('score_pp')
    select=get('select_pp')
    gqa=get('gqa_pp')
    rate=(n*2048*512*10)/gqa/1e6
    remote_ms=sum(float(x['ms']) for x in rows if int(x['k'])==k and x['group']=='remote_push' and x['phase']=='dec')/2
    row=dict(k=k,Q3_ideal_fraction=b/(a+b),Q3_16aligned=round(288*b/(a+b))*16,
             balance_ideal_saved_ms=max(a,b)-2*a*b/(a+b),work_pairs=pairs,
             fp32_single_pass_GiB=pairs*4/2**30,fp32_store_3reads_GiB=pairs*16/2**30,
             GQA_logical_GBs_approx=rate,score_ms=scores,select_ms=select,gqa_ms=gqa,
             select_half_saved_ms=select*.5,joint_10pct_saved_ms=(scores+select)*.1,
             joint_20pct_saved_ms=(scores+select)*.2,gqa_5pct_saved_ms=gqa*.05,
             remote_push_20pct_saved_us=round(remote_ms*.2*1000,6))
    out.append({x:round(y,6) for x,y in row.items()})
write('qsa_model.csv',out)

def lc(n,x):
    return math.lgamma(n+1)-math.lgamma(x+1)-math.lgamma(n-x+1)
def less(N,B,S,j):
    # Number of sampled scores in first B positions of the *full* total ordering
    return sum(math.exp(lc(B,x)+lc(N-B,S-x)-lc(N,S)) for x in range(j))
t=[]
for N in (32768,65536,131072):
    for sample in (1024,2048,4096):
        j=sample*1024//N
        # first j-th best of sample cut gives R survivors, using >=
        under=max(0.,1-less(N,511,sample,j))
        over=less(N,2048,sample,j)
        p_tile=1-(1-under-over)**16 # independent rows only
        t.append(dict(N=N,sample=sample,j=j,mean_cand=round(j*(N+1)/(sample+1),2),
            under_pct=round(100*under,7),over_pct=round(100*over,7),
            fail_pct=round(100*(under+over),7),retry_tile_pct_indep=round(100*p_tile,6),
            rescored_pct_if_16row_tile_fallback_indep=round(100*(sample/N+p_tile),6),
            rescored_pct_if_full_row_fallback=round(100*(sample/N+under+over),6)))
write('qsa_threshold.csv',t)
