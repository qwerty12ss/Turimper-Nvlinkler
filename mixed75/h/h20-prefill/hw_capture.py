"""Optional Nsight Systems counters only for the two-rank audit phase."""
from pathlib import Path
import os,subprocess,time
def start(root,tag):
    assert tag in [f'bits{k}p{m}' for k in [128,256,512] for m in range(2048)]
    assert Path.cwd().name=='tp2-prefill20-1216'
    assert root.resolve().parent==Path('/dev/shm')
    ns=Path('../tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/nsys').resolve(strict=True)
    loc=root/('hw-'+tag)
    loc.mkdir(mode=0o700)
    log=loc/'nsys.log'
    with log.open('wb') as f:
        # Sampling lasts only as long as this instance of the unprivileged client.
        args=['sudo','-n',str(ns),'profile','-s','none','--cpuctxsw=none','--trace=none',
              '--gpu-metrics-devices=3,4','--gpu-metrics-set=tu10x','--gpu-metrics-frequency=3000',
              '-o',str(loc/'metrics'),'/usr/bin/tail','--pid='+str(os.getpid()),'-s','.15','-f','/dev/null']
        p=subprocess.Popen(args,cwd=loc,stdout=f,stderr=subprocess.STDOUT,umask=0o022)
    for _ in range(60):
        if p.poll() is not None or 'Collecting data' in log.read_text(errors='replace'):break
        time.sleep(.1)
    time.sleep(1)
    if tag.startswith('bits512'):
        # Keep the last strip of hardware samples past the warm decode.
        import atexit
        atexit.register(time.sleep,3)
