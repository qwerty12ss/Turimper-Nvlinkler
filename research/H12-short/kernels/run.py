"""Call only as bash lab.sh gate.py /absolute/path/run.py <test> inside a private H11/H12 test checkout."""
import os,sys,subprocess,time,hashlib
from pathlib import Path
assert __debug__
os.umask(0o077)
h=Path(__file__).parent.resolve()
assert Path.cwd().name.startswith(('tp2-H11-','tp2-H12-')) and 'engine' in Path.cwd().name
ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(ids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==ids
n=sys.argv[1]
assert n in ('sum','mem','out','joint','both') and (h/(n+'.so')).is_file()
files=['run.py','bench.py','sweep.py','sum.so','sum.cu','gen_sum.py','route_masks.cuh']
if n!='sum':files+=['families.py',n+'.so',n+'.cu','gen_'+n+'.py']
d=h/f'{n}-results'
if d.is_dir():d.rename(h/f'{n}-previous-{int(time.time())}')
d.mkdir(mode=0o700)
env=dict(os.environ)
env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
           TMPDIR='/dev/shm',VLLM_NO_USAGE_STATS='1',CUDA_MODULE_LOADING='LAZY',
           XDG_CACHE_HOME=str(h/'cache'),CUDA_CACHE_PATH=str(h/'cache/cuda'))
def sig():return ''.join(hashlib.sha256((h/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files)
before=sig()
with (d/'run.log').open('w') as f:
    proc=subprocess.run([sys.executable,'-Bu',str(h/'sweep.py'),n,str(d)],cwd=h,
                        env=env,stdout=f,stderr=subprocess.STDOUT)
print((d/'run.log').read_text()[-1600:],flush=True)
proc.check_returncode()
assert sig()==before and (d/'choice.json').is_file()
(d/'pass.sha256').write_text(before)
print('Verified',d,flush=True)
