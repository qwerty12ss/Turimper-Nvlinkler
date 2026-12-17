"""Call only via run.sh under the H13 lab TP2 gate."""
from pathlib import Path
import sys,os,subprocess as sp,datetime,csv,statistics,time
D=Path(__file__).resolve().parent
X=D.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H13-lab-engine-1216'
ncu=X.parent/'tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/ncu'
fields=dict(issued='sm__issue_active.avg.pct_of_peak_sustained_elapsed',lg='smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct',inst='smsp__inst_executed.sum',sect='l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',ns='gpu__time_duration.sum',sm='sm__throughput.avg.pct_of_peak_sustained_elapsed',
    dram='gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',read='dram__bytes_read.sum',
    write='dram__bytes_write.sum',tensor='sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active',
    L1='l1tex__t_sector_hit_rate.pct',L2='lts__t_sector_hit_rate.pct',
    occ='sm__warps_active.avg.pct_of_peak_sustained_active',
    long_score='smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',
    eligible='smsp__warps_eligible.avg.per_cycle_active',regs='launch__registers_per_thread',
    waves='launch__waves_per_multiprocessor')
def read(path):
    with path.open() as f:
        it=csv.reader(f)
        keys=next(row for row in it if 'Kernel Name' in row)
        units=next(it)
        for row in it:
            if len(row)!=len(keys):continue
            yield dict(zip(keys,row))
def value(d,key):
    try:return float(d.get(key,'').replace(',',''))
    except ValueError:return None
def parse(path,rank):
    calls=list(read(path))
    assert len(calls)==12,(len(calls),path)
    for i,d in enumerate(calls):
        k=(128,256,512)[i//4]
        kind,reg,name=[('R6-W13',65,'merge13'),('R6-W2',64,'grouped2'),('pair16-W13',65,'merge13'),('addr-W2',64,'grouped2')][i%4]
        row=dict(k=k,gpu=3+rank,kernel=kind,unique={128:36,256:34,512:30}[k])
        row.update({a:value(d,key) for a,key in fields.items()})
        assert name in d['Kernel Name'] and row['regs']==reg,(d['Kernel Name'],row)
        yield row
def save(out,rows):
    with (out/'ncu.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    os.umask(0o077)
    assert __debug__ and Path.cwd()==X and not Path('STOP').exists() and os.environ.get('VLLM_API_KEY')
    ids=sp.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==ids
    os.chdir(D)
    sp.run(['sha256sum','-c','--quiet','manifest.sha256'],check=True)
    out=D/datetime.datetime.now().strftime('results-%Y%m%d-%H%M%S')
    out.mkdir(mode=0o700)
    print('H14 NCU',out,flush=True)
    rows=[]
    t0=time.monotonic()
    for rank in [0,1]:
        raw=out/f'rank{rank}.csv'
        log=out/f'rank{rank}.log'
        argv=['sudo','-n',str(ncu),'--clock-control','none','--cache-control','all',
              '--replay-mode','kernel','--section','SpeedOfLight','--section','Occupancy',
              '--section','WarpStateStats','--section','SchedulerStats',
              '--metrics',','.join(fields[k] for k in ('tensor','read','write','L1','L2','long_score','lg','inst','sect')),
              '--launch-skip','4','--launch-count','12','--csv','--page','raw','--print-units','base',
              str(D/'replay'),str(rank)]
        with raw.open('w') as f,log.open('w') as err:
            rc=sp.run(argv,stdout=f,stderr=err,cwd=out).returncode
        if rc:
            print(log.read_text()[-700:],raw.read_text()[-300:],flush=True)
            raise RuntimeError(('NCU exit',rank,rc))
        batch=list(parse(raw,rank))
        rows.extend(batch)
        save(out,rows)
        print('Rank',rank,round(time.monotonic()-t0,2),'s',flush=True)
    for tag in ('R6-W13','R6-W2','pair16-W13','addr-W2'):
        r=[x for x in rows if x['kernel']==tag]
        print(tag,{k:round(statistics.median(x[k] for x in r),3) for k in fields if all(x[k] is not None for x in r)},flush=True)
    (out/'COMPLETE').write_text('24 kernels\n')
if __name__=='__main__':main()
