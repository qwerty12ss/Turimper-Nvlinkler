from pathlib import Path
import os,subprocess as sp,sys
env=os.environ
idx=env['CUDA_VISIBLE_DEVICES']
assert idx=='GPU-PAIR-B0'
ncu=(Path('../qwen4-35b-sm75-tp2-20261204/performance/tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/ncu')).absolute()
fields=['dram__bytes_read.sum','dram__bytes_write.sum','lts__t_sector_hit_rate.pct','sm__cycles_active.avg.pct_of_peak_sustained_elapsed','sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active','launch__registers_per_thread','sm__warps_active.avg.pct_of_peak_sustained_active','smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct']
cmd=['sudo','-n','env','CUDA_VISIBLE_DEVICES='+idx,'CUDA_DEVICE_ORDER=PCI_BUS_ID',str(ncu),'--clock-control','none','--cache-control','all','--replay-mode','kernel','--metrics',','.join(fields),'--csv','--page','raw','--print-units','base',str(Path('build/probe').absolute()),'ncu']
if 'ncurt' in sys.argv[1]:
 cmd[-1]='ncurt'
 cmd.insert(5,'LD_LIBRARY_PATH='+env['LD_LIBRARY_PATH'])
with open(sys.argv[1]+'.csv','w') as f: sp.run(cmd,stdout=f,check=True)
