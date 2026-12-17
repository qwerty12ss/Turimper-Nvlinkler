"""Log clocks during profiling, never change power, voltage or clock settings."""
from pathlib import Path
import os,json,csv,subprocess,time,statistics as st,sys,datetime
from stage import Y,W,F
sample=Y/'freq.csv'
if len(sys.argv)>1 and sys.argv[1]=='capture':
    with sample.open('x') as out:
        f=csv.writer(out)
        t0=time.monotonic()
        while time.monotonic()-t0<340 and not (W/'STOP').exists() and not (Y/'tasks/09.done').exists():
            a=time.time_ns()
            v=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=index,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu','--format=csv,noheader,nounits'],text=True)
            b=time.time_ns()
            for row in csv.reader(v.splitlines()):f.writerow([(a+b)//2,b-a,*map(str.strip,row)])
            out.flush();time.sleep(1)
    sys.exit(0)
with sample.open() as p:rows=list(csv.reader(p))
with (F/'data/clocks.csv').open('w') as dest:
    w=csv.writer(dest,lineterminator='\n');w.writerow(['tag','gpu','from_prepared_ms','sampling_time_ms','sm_mhz','mem_mhz','power_w','limit_w','temp_c'])
    for rank in [0,1]:
        workers=list(map(json.loads,(W/f'time13-{rank}.jsonl').read_text().splitlines()))
        for worker in workers:
            tag=worker['name']
            if not tag.startswith('bits') or '-000-' not in tag:continue
            base=worker['worker_epoch_ns']
            a=base+round(worker['ms']['prepared']*1e6)
            b=base+round(worker['ms']['last_chunk']*1e6)
            v=[u for u in rows if int(u[2])==rank+3 and a+int(u[1])<int(u[0])<b-int(u[1])]
            if not v:continue
            for ts,duration,gpu,*data in v:w.writerow([tag,gpu,round((int(ts)-a)/1e6,2),round(int(duration)/1e6,2),*data])
            print(tag,rank+3,len(v),*(round(st.median(float(u[i]) for u in v),2) for i in [3,4,5,7]))
