"""Fourth gated step. No exterior writes. Invoke using bash micro.sh raw kernels/stage4.py pairmix."""
import sys,os,subprocess,hashlib,time
from pathlib import Path
assert __debug__
os.umask(0o077)
h=Path(__file__).parent.resolve()
assert Path.cwd().name.startswith(('tp2-H11-','tp2-H12-')) and 'engine' in Path.cwd().name
ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(ids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==ids
stage=sys.argv[1]
assert stage in ('pairmix','stride13','bucket','fuse4','keep8')
files=['stage4.py','campaign4.py','campaign.py','bench.py','cross.py','merge.so','narrow.so','rate.so','sum.so','mem.so','combine.so',
       'combine-results/choice.json','rate-results/choice.json','merge-results/choice.json',stage+'.so',stage+'.cu',stage+'.py','gen_'+stage+'.py']
if stage=='keep8':files+=['cache_cpu.py','keep_runtime.py','opt.so','opt.cu','build_keep8.sh']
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
outputs=['choice.json','summary.csv','checks.csv','raw.csv']+(['cases.csv'] if stage=='keep8' else ['edge.csv','screen-checks.csv','inputs.sha256'])
before+=''.join(hashlib.sha256((d/f).read_bytes()).hexdigest()+'  '+(d/f).relative_to(h).as_posix()+'\n' for f in outputs)
(d/'pass.sha256').write_text(before)
print('Verified',d,flush=True)
