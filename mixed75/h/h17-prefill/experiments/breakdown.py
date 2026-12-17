"""Diagnostic pass only. This profile never enters the timing tables."""
exec(open('combined.py').read().split("with open('combined.csv'")[0])
from collections import defaultdict
import time,subprocess
from torch.profiler import profile, ProfilerActivity
with open('activity.csv','w') as f,open('power.csv','w') as nv:
    out=csv.writer(f)
    out.writerow(['step','mode','name','calls','mean_total_ms'])
    poll=subprocess.Popen(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=timestamp,name,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,utilization.memory,power.draw,power.limit','--format=csv','-lms','200'],stdout=nv)
    try:
        for step in (28,56,113):
            width=1152*step
            vis=(t.arange(1,4609,device='cuda',dtype=t.int32)//4)+width-1152
            for mode in [0,3]:
                pp17.begin(dict(cfg,prefill17=mode))
                states.copy_(init)
                for _ in range(10):one()
                t.cuda.synchronize()
                rep=8
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False) as p:
                    for _ in range(rep):one()
                    t.cuda.synchronize()
                events=defaultdict(list)
                for e in p.events():
                    if e.device_type == t.autograd.DeviceType.CUDA:
                        events[e.name].append(e.device_time_total)
                assert events
                for name,us in events.items():
                    out.writerow([step,mode,name,len(us)/rep,sum(us)/(1000*rep)])
                print(step,mode,len(events),round(sum(map(sum,events.values()))/rep/1000,4),flush=True)
                f.flush()
    finally:
        poll.terminate()
        poll.wait()
