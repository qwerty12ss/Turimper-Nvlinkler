"""Launch a short SM75 operation test inside the existing priority gate."""
import sys,os,subprocess
from pathlib import Path
home=Path(__file__).parent.resolve()
assert Path.cwd().name.startswith(('tp2-H11-tests-','tp2-H12-'))
gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(gpuids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==gpuids
cmd=(home/sys.argv[1]).resolve()
assert cmd.is_relative_to(home) and cmd.suffix in ('.py','.sh')
subprocess.run((['bash'] if cmd.suffix=='.sh' else [sys.executable,'-Bu'])+[str(cmd),*sys.argv[2:]],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'3,4','TMPDIR':str(Path(os.environ['vault'])),'PYTHONDONTWRITEBYTECODE':'1'})
