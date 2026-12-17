import os,subprocess as sp,runpy,csv
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]=='GPU-PAIR-B0'
D=Path.cwd()/'v3'
M=runpy.run_path(os.environ['L']+'/ncu/run.py')
with open('data/graphc.csv','w') as f:sp.run([D/'lab/micro'],check=True,timeout=20,stdout=f)
metrics=dict(M['fields'],barrier='smsp__warp_issue_stalled_barrier_per_warp_active.pct',memory='smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct',stall_wait='smsp__warp_issue_stalled_wait_per_warp_active.pct')
args=['sudo','-n','env','CUDA_VISIBLE_DEVICES='+os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0],str(M['ncu']),'--clock-control','none','--cache-control','all','--replay-mode','kernel',
      '--section','SpeedOfLight','--section','Occupancy','--section','WarpStateStats','--section','SchedulerStats',
      '--metrics',','.join(metrics.values()),'--kernel-name-base','function','--kernel-name','regex:^(inner|apply_down|keep_norm|keep_top|store22|keep_input22|gating22|keep_attention22)$','--launch-count','8','--csv','--page','raw','--print-units','base',str(D/'lab/micro'),'ncu']
p=D/'lab/ncu.csv'
with p.open('w') as f:sp.run(args,stdout=f,timeout=65,check=True)
rows=[dict(kernel=q['Kernel Name'].split('(')[0],**{a:M['value'](q,key)for a,key in metrics.items()}) for q in M['read'](p)]
print('records',len(rows))
assert len(rows)==8
with open('data/ncuc.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
