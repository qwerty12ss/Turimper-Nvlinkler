"""Bank W2 gated step. No exterior writes. Invoke using bash micro.sh raw kernels/stage7.py."""
import sys,os,subprocess,hashlib,time
from pathlib import Path
assert __debug__
os.umask(0o077)
h=Path(__file__).parent.resolve()
assert Path.cwd().name.startswith(('tp2-H11-','tp2-H12-')) and 'engine' in Path.cwd().name
ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(ids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==ids
assert len(sys.argv)==1
stage='bank2'
# Re-specialise before hashing only if the previous round changed W2.
import control7
key=control7.prior()['grouped']
if 'int bank2_control(){return '+str(key)+';}' not in (h/'bank2.cu').read_text():
    subprocess.run(['bash','build_bank2.sh',str(key)],cwd=h,check=True)

files=['stage7.py','campaign4.py','campaign.py','bench.py','cross.py','merge.so','narrow.so','rate.so','sum.so','mem.so','combine.so',
       'combine-results/choice.json','rate-results/choice.json','merge-results/choice.json',stage+'.so',stage+'.cu',stage+'.py','gen_'+stage+'.py']
files+=['words_p.so','words_p.cu','gen_packed.py','build_packed.sh','replay5.py','cache_cpu.py','keep_runtime.py','opt.so','keep8.so','wordops.cuh','word_bits.py','word_cases.py',
        'word_base.py','stage4_install.py','pairmix.so','stride13.so','build_words.sh']
files+=['bank_cases.py','control7.py','check_bank2.py','build_bank2.sh','stage5_install.py',
        'stripe_install.py','stripes_p.so','stripes_p.cu','words.so','gen_words.py','gen_stripes.py']
files+=['active13.so','active13.cu','gen_active13.py','active_install.py','control6.py']
for prior in ('words','stripes','active13'):
    name=prior+'-results/pass.sha256'
    if (h/name).is_file():files.extend([name,prior+'-results/choice.json'])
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
outputs=['choice.json','summary.csv','checks.csv','raw.csv','cases.csv','edge.csv','screen-checks.csv','inputs.sha256',
         'r5.json','bits.csv','screen-summary.csv','screen-raw.csv']
before+=''.join(hashlib.sha256((d/f).read_bytes()).hexdigest()+'  '+(d/f).relative_to(h).as_posix()+'\n' for f in outputs)
(d/'pass.sha256').write_text(before)
print('Verified',d,flush=True)
