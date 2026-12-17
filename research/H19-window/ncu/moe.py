import os,runpy,subprocess as sp,csv
from pathlib import Path
D=Path(__file__).resolve().parent
M=runpy.run_path(os.environ['L']+'/ncu/run.py')
fields=dict(M['fields'],barrier='smsp__warp_issue_stalled_barrier_per_warp_active.pct',short_score='smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct',stall_wait='smsp__warp_issue_stalled_wait_per_warp_active.pct',active='sm__cycles_active.avg.pct_of_peak_sustained_elapsed')
ids=sp.check_output(['nvidia-smi','-i','1,2','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==ids and len(ids)==2
rows=[]
for i in [0,1]:
 path=D/f'gpu{i+1}.csv'
 cmd=['sudo','-n','env','CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES='+os.environ['AUX_DEVICES'],str(M['ncu']),'--clock-control','none','--cache-control','all','--replay-mode','kernel',
      '--section','SpeedOfLight','--section','Occupancy','--section','WarpStateStats','--section','SchedulerStats',
      '--metrics',','.join(fields.values()),'--launch-skip','2','--launch-count','7','--csv','--page','raw','--print-units','base',str(D/'replay'),str(i)]
 with path.open('w') as f,path.with_suffix('.log').open('w') as err:
    sp.run(cmd,stdout=f,stderr=err,cwd=D,check=True)
 obs=list(M['read'](path));assert len(obs)==7
 for j,row in enumerate(obs):
    name=['merge13','grouped2'][j%2] if j<6 else 'up4'
    assert name in row['Kernel Name'],row['Kernel Name']
    data={a:M['value'](row,m) for a,m in fields.items()}
    rows.append(dict(gpu=i+1,k=[128,256,512,'synthetic'][j//2],kernel=name,**data))
    print(i+1,name,*[data[k] for k in ('regs','occ','long_score','dram','tensor','barrier')])
 with (D.parent/'data/moe-profile.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
