"""Additional gated control, launched by lab.sh gate.py. Does not modify stage 12 outputs."""
import os,subprocess
from pathlib import Path
assert Path.cwd().name.startswith('tp2-H11-tests-')
home=Path(__file__).parent.resolve()
gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(gpuids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==gpuids
subprocess.run(['bash',str(home/'run12c.sh')],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'3,4'})
