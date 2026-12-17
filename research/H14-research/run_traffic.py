"""Run using the private lab gate with both ranks idle and exclusive."""
import os,subprocess
from pathlib import Path
src=Path(__file__).resolve().parent
env=dict(os.environ)
env.pop('VLLM_API_KEY',None)
physical=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(physical)==2 and env['CUDA_VISIBLE_DEVICES'].split(',')==physical
env.update(OMP_NUM_THREADS='2',OMP_PLACES='{19},{30}',OMP_PROC_BIND='true')
p=subprocess.run(['numactl','-N','1','-m','1','./traffic'],check=True,stdout=subprocess.PIPE,env=env,cwd=src)
assert len(p.stdout.splitlines())==181
(src/'traffic.csv').write_bytes(p.stdout)
