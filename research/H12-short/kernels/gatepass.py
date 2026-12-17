"""Fifth gated step. No exterior writes. Invoke using bash micro.sh raw kernels/gatepass.py."""
import sys,os,subprocess,hashlib,time
from pathlib import Path
assert __debug__
os.umask(0o077)
h=Path(__file__).parent.resolve()
assert Path.cwd().name.startswith(('tp2-H11-','tp2-H12-')) and 'engine' in Path.cwd().name
ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(ids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==ids
stage='gate16'
assert len(sys.argv)==1
files=['gatepass.py','gate16.py','gate16.so','gate16.cu','gen_gate16.py','gate16_runtime.py','bench.py','opt.so',
       'keep8.so','keep_runtime.py','cache_cpu.py','word_base.py','stage4_install.py']
d=h/f'{stage}-results'
if d.is_dir():d.rename(h/f'{stage}-previous-{int(time.time())}')
d.mkdir(mode=0o700)
env=dict(os.environ)
env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
           TMPDIR='/dev/shm',VLLM_NO_USAGE_STATS='1',CUDA_MODULE_LOADING='LAZY',
           XDG_CACHE_HOME=str(h/'cache'),CUDA_CACHE_PATH=str(h/'cache/cuda'))
def sig():return ''.join(hashlib.sha256((h/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files)
before=sig()
with (d/'run.log').open('w') as f:
    proc=subprocess.run([sys.executable,'-Bu',str(h/(stage+'.py')),str(d)],cwd=h,
                        env=env,stdout=f,stderr=subprocess.STDOUT)
print((d/'run.log').read_text()[-1600:],flush=True)
proc.check_returncode()
assert sig()==before and (d/'summary.csv').is_file()
outputs=['choice.json','summary.csv','projection.csv','matrix-3.csv','matrix-4.csv']
if (d/'raw.csv').exists():
    outputs+=['raw.csv']+[tag+'-'+name+'.csv' for tag in ('screen-route','verify-route','verify-projection') for name in ('raw','summary','checks')]
before+=''.join(hashlib.sha256((d/f).read_bytes()).hexdigest()+'  '+(d/f).relative_to(h).as_posix()+'\n' for f in outputs)
(d/'pass.sha256').write_text(before)
print('Verified',d,flush=True)
