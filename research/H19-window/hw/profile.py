from data18 import *
import subprocess as sp,runpy
D=T/'hw'
M=runpy.run_path(os.environ['L']+'/ncu/run.py')
fields=M['fields']
pairs=[s.split(', ') for s in sp.check_output(['nvidia-smi','-i','1,2','--query-gpu=uuid,pci.bus_id','--format=csv,noheader'],text=True).splitlines()]
assert len(pairs)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[s[0] for s in pairs]
assert (Z/'STOP').exists() and Path.cwd()==Z
rows=[]
vs=['base','s29','base','s24','base','s24','base','h13','down','local6']
for i,(_,bus) in enumerate(pairs):
    tag='final-'+str(i+1)
    path=D/(tag+'.csv')
    cmd=['sudo','-n','env','CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES='+os.environ['AUX_DEVICES'],str(M['ncu']),'--clock-control','none','--cache-control','all','--replay-mode','kernel',
         '--section','SpeedOfLight','--section','Occupancy','--section','WarpStateStats','--section','SchedulerStats',
         '--metrics',','.join(fields.values()),'--kernel-name-base','function','--kernel-name','regex:.*(Kernel2|mat18|gemm|Gemm|multiply15|head18|down|local18).*',
         '--csv','--page','raw','--print-units','base',str(D/'driver'),bus[-12:],str(D/'mat.so'),str(Z/'libstatic15.so'),str(D/'head.so'),str(D/'fuse.so'),str(Z/'hcnext.so')]
    with path.open('w') as f,(D/(tag+'.log')).open('w') as err:
        rc=sp.run(cmd,stdout=f,stderr=err,cwd=D).returncode
    assert rc==0,(tag,rc)
    obs=list(M['read'](path))
    assert len(obs)==len(vs),[r['Kernel Name'] for r in obs]
    for j,row in enumerate(obs):
        data={k:M['value'](row,m) for k,m in fields.items()}
        var=vs[j]
        n=[2048,5248,6144,124160,272][j//2]
        rows.append(dict(gpu=i+1,n=n,mode=var,kernel=row['Kernel Name'],**data))
        print(tag,n,var,*[data[k] for k in ('regs','occ','long_score','dram','tensor')])
    save('selected-profile.csv',rows)
