"""Collect paired-rank measurements and conditional time/acceptance budgets. No GPU."""
from pathlib import Path
import math,csv,json
import numpy as np
from statistics import mean
here=Path(__file__).resolve().parent
h9=here.parents[1]/'qwen4-fp8-sm75-tp2/mixed75/h/h9/results'
d=h9/'profile'
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def save(p,rows):
    with open(here/p,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
        for row in rows:w.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
lab={int(x['prompt']):x for x in read(h9/'all9.csv') if x['tag']=='coldbest'}
cases=read(here/'draft_cases.csv')
forecasts=[]
for e in cases:
    W=int(e['windows']);M=int(e['generated'])-1
    t=1000*float(e['elapsed_s'])/W;a=int(e['accepts'])
    assert abs(M/W*1000/t-float(e['tps']))<1e-4
    correction=M-W-a
    for goal in (200,220,240):
        for gain in (0,.1,.25,.5,1.0,1.5,2.0):
            T=t-gain
            limit=math.floor(M*1000/goal/T)
            actual=W-max(1,min(M,limit))
            need=(goal*T/1000-1-correction/W)*100/7
            forecasts.append(dict(source=e['source'],task=e['task'],prompt=e['prompt'],goal=goal,
                saving_ms=gain,base_ms=t,base_tps=M/W*1000/t,base_pct=a*100/(W*7),
                max_windows_at_goal=limit,fewer_windows_if_needed=max(0,actual),
                pct_at_integer_windows_fixed_total_tail=(M-limit-correction)*100/(7*limit),
                pct_needed_fixed_tail_per_window=need,delta_pp=need-a*100/(W*7),
                **{'tps_gain_pp_'+str(j):1000*(M/W+7*j/100)/T for j in (0,1,2,3,5)}))
save('forecasts.csv',forecasts)
hardware=[];regions=[];power=[]
intervals=read(here/'intervals.csv')
for k in (128,256,512):
    inputs=lab[k*1024]
    for phase in ('pp','dec'):
        steps=[x for x in read(d/f'steps{k}.csv') if x['phase']==phase]
        ranks=[[x for x in steps if int(x['gpu'])==gpu] for gpu in [3,4]]
        assert len(ranks[0])==len(ranks[1])
        fields='HC PLE GDN QSA MoE verify DFlash TP cache setup candidates commit tail'.split()
        def pair(key):return np.array([[float(q[key]) for q in rows] for rows in ranks])
        wall=pair('ms')
        assert abs(sum(pair(x) for x in fields)-wall).max()<.01
        for key in ['ms','idle_ms','mark_ms','overlap_ms']+fields:
            vals=pair(key)
            sub=[x for x in intervals if int(x['k'])==k and x['phase']==phase and x['group']==key]
            avg=mean([float(x['solo_ms']) for x in sub]) if sub else ''
            regions.append(dict(k=k,phase=phase,stage=key,n=wall.shape[1],ms_gpu3=vals[0].mean(),ms_gpu4=vals[1].mean(),mean_ms=vals.mean(),time_s_per_rank=vals.mean()*wall.shape[1]/1000,
                pct_phase=100*vals.sum()/wall.sum(),p95_gpu3=np.percentile(vals[0],95),p95_gpu4=np.percentile(vals[1],95),solo_kernel_ms=avg))
        # Energy from the same instrumented runs, by trapezoidal integration over observed time only.
        therm=[x for x in read(d/f'thermal{k}.csv') if x['phase']==phase]
        for x in read(d/f'hw{k}.csv'):
            if x['phase']!=phase:continue
            g=int(x['gpu'])
            sensors=[r for r in therm if int(r['card'])==g]
            times=np.array([float(r['relative_ms'])/1e3 for r in sensors])
            watts=np.array([float(r['power_W']) for r in sensors])
            assert len(times)>2 and np.all(np.diff(times)>0)
            seconds=times[-1]-times[0]
            joules=np.sum(.5*(watts[1:]+watts[:-1])*np.diff(times))
            keys='k gpu phase coverage_pct sm_active sm_issue tensor_or_fp16x2 dram_read dram_write pcie_rx pcie_tx MHz mem_MHz mV core_C power_W cap thermal free_MiB_min'.split()
            hardware.append({**{q:x[q] for q in keys},'integrated_s':seconds,'observed_J':joules,'observed_mean_W':joules/seconds})
        a,b=hardware[-2:]
        time=wall.sum()*.0005
        both=a['observed_mean_W']+b['observed_mean_W']
        work=k*1024 if phase=='pp' else int(inputs['generated'])-1
        power.append(dict(k=k,phase=phase,profile_s=time,observed_mean_both_W=both,
            tokens=work,estimate_J_per_token_profiled=time*both/work,
            implied_J_per_token_unprofiled_at_same_W=both/float(inputs['prefill_tps' if phase=='pp' else 'decode_tps'])))
save('stages.csv',regions);save('hardware.csv',hardware);save('energy.csv',power)
assert len(hardware)==12 and len(forecasts)==105
print("H9 phase, telemetry and 105 targets checked")
