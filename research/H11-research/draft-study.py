"""Reproduce the H11 draft analysis offline, CPU only. No raw text or token IDs."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'qwen4-35b-sm75-tp2-20261204' / 'performance'
COMBO = BASE / 'tp2-H10-combo-1215'
LAB = BASE / 'tp2-H10-lab-1215' / 'draft'
def save(name, rs):
    with (HERE / ('draft-' + name + '.csv')).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rs[0]))
        out.writeheader()
        out.writerows(rs)

diag = list(csv.DictReader((HERE.parent / 'H10-results/draft/diagnostics.csv').open()))
audit = [r for r in diag if r['run']=='auditD3']
fit = np.fromfile(COMBO / 'draft-prod/src/draft_fit.bin', dtype='<f4')
assert fit.shape == (60,)
coefs = fit[56:].reshape(2,2)
allrows = []
for r in diag:
    if r['run']!='coldFit':
        continue
    task = r['k'] + '-' + r['task']
    m = np.load(LAB / (task + '.npy'), allow_pickle=False)
    assert m.shape == (int(r['available_parent_rows']), 36)
    cell,y,n,a=m[:,:4].astype('i').T
    x,b=m[:,4:20],m[:,20:]
    side=cell//4%2
    def ranks(vals):
        v=vals[np.arange(len(y)),y][:,None]
        # Count ties before slot y. Rank is 0-based, 16 = absent.
        return np.where(y<0,16,((vals>v)|((vals==v)&(np.arange(16)[None,:]<y[:,None]))).sum(1))
    pos=ranks(x)
    slope=coefs[side]
    adjusted = ((1.+slope[:,0,None].astype('d'))*x).astype('f')
    new=ranks((adjusted+slope[:,1,None].astype('d')*b).astype('f'))
    miss=a==0
    assert a.sum()==int(r['verified_edges'])
    assert (y>=0).sum()==int(r['available_parent_hits'])
    stop=int(r['stops'])
    assert miss.sum() + int(r['terminal_unexpanded']) == stop
    def count(mask):
        return int((miss & mask).sum())
    counts=dict(task=task,windows=int(r['windows']),rows=len(y),stops=stop,
                terminal_unexpanded=int(r['terminal_unexpanded']),absent=count(y<0),
                no_child_hit=count((n==0)&(y>=0)),no_child_rank1=count((n==0)&(pos==0)),
                reorder_hit=count((n>0)&(y>=0)),reorder_next=count((n>0)&(pos==n)),
                reorder_beyond4=count((n>0)&(pos>=4)&(y>=0)),
                mismatch=int(((pos<n)!=a).sum()),gains=count(new<n),losses=int(((new>=n)&(a==1)).sum()))
    assert sum(counts[x] for x in ('terminal_unexpanded','absent','no_child_hit','reorder_hit'))==stop
    allrows.append(counts)
totals={key:sum(r[key] for r in allrows) for key in counts if key!='task'}
save('errors',allrows+[dict(task='ALL',**totals)])
assert sum(int(r['stops']) for r in audit)==sum(sum(int(r[q]) for q in ('absent_in_shortlist','in_shortlist_below_raw16','in_raw16_not_a_child')) for r in audit)

rates=[]
for r in csv.DictReader((COMBO/'tables/overall.csv').open()):
    if r['tag']!='H10' or r['group'] not in ['128','256','512','all','heldout8']: continue
    m=float(r['window'])
    u=(int(r['tokens'])-int(r['n']))/int(r['windows'])
    assert abs(u*1000/m-float(r['decode']))<1e-6
    for extra in (-100,-60,-30,0,50,100,200,300,500):
        # d_accept in percentage points at fixed K7, target acceptance denominator;
        # emitted end-of-response corrections held constant.
        cost=m+extra/1000
        dp=lambda ratio: round(u*(cost/m*ratio-1)/.07,5)
        rates.append(dict(k=r['group'],window=round(m,6),useful=round(u,6),extra_us=extra,
                          even_pp=dp(1),plus2_pp=dp(1.02),plus5_pp=dp(1.05),
                          same_accept_tps=round(u*1000/cost,3),
                          plus_one_pp_tps=round((u+.07)*1000/cost,3),
                          for240_pp=round((.24*cost-u)/.07,4)))
save('thresholds',rates)

profiles=[]
H9=HERE.parents[1]/'qwen4-fp8-sm75-tp2/mixed75/h/h9/results/profile'
for k in (128,256,512):
    records=list(csv.DictReader((H9/f'kernel_stages{k}.csv').open()))
    for g in ('3','4'):
        dec=[r for r in records if r['gpu']==g and r['phase']=='dec']
        draft={int(r['kernel_id']):r for r in dec if r['region']=='DFlash'}
        idx,=[j for j,r in draft.items() if 'AllGather' in r['name']]
        names=['AllGather','MaxNanFunctor','DivFunctor','MulFunctor']
        for d,name in enumerate(names):
            assert name in draft[idx+d]['name'], draft[idx+d]
            assert draft[idx+d]['calls']==draft[idx]['calls']
        gather,amax,ratio,mul=[float(draft[idx+d]['ms_per_step'])*1e3 for d in range(4)]
        head,=[float(r['ms_per_step'])*1e3 for r in dec if r['region']=='candidates' and r['grid']=='8x192x1' and 'cutlass' in r['name']]
        p=dict(k=k,gpu=g,first_kernel_id=idx,gather=gather,amax=amax,div=ratio,mul=mul,
               local_sum=amax+ratio+mul,with_collective=gather+amax+ratio+mul,head=head)
        profiles.append({key:round(v,3) if isinstance(v,float) else v for key,v in p.items()})
save('timing',profiles)
