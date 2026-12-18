"""Local engineering harness, run interactively with env.sh on the isolated GPUs."""
import sys
import os
from pathlib import Path
from contextlib import ExitStack
import time
import json
import atexit

here = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(here),str(here.parents[1]/'local-model-router')]
import gpu_priority as priority

pair = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(pair)==2 and all(u.startswith("GPU-") for u in pair)
lease = ExitStack()
atexit.register(lease.close)
lease.enter_context(priority.acquire(pair, priority.ROUTER, "Turimper Nano measurements", 120))
lease.enter_context(priority.mining_pause(pair))
from engine import Engine, STATE, sync, torch
from service import Session, load_profile
for _ in range(90):
    if all(torch.cuda.mem_get_info(i)[0]>20.99*2**30 for i in (0,1)):
        break
    time.sleep(.5)
if any(x.endswith("resume_sparse.py") for x in sys.argv):
    import subprocess
    for test in ("test_cuda.py","test_storage.py"):
        subprocess.run([sys.executable,str(here/test)],check=True)
profile=load_profile(here/'results/calibrated.json')
mixprior=profile
m=Engine(profile=profile,compact=int(os.getenv('NEMO_COMPACT',0)),slots=int(os.getenv("NEMO_SLOTS",288)),extended=True,accelerated=True,striped=True,paged=bool(int(os.getenv('NEMO_PAGED',0))),elastic=bool(int(os.getenv('NEMO_ELASTIC',0))),host_node=int(os.environ['NEMO_HOST_NODE']) if os.environ.get('NEMO_HOST_NODE') else None)
from batch.session import BatchedSession
bsession=session=BatchedSession(m,262144)
cache=m.residency
pr=bsession.spec.draft
v=pr.v
draft=pr.draft
import engine,importlib
import batch.prefill as bp
import batch.index as bi
import batch.session as bs
import ctypes as C
docs=(here.parent/'docs/TURING.md').read_text()[:10000]
if (STATE/'prof/synthetic.txt').exists():docs=(STATE/'prof/synthetic.txt').read_text()
if (STATE/'prof/traces.pt').exists():
    cal,samples,tracks=torch.load(STATE/'prof/traces.pt',weights_only=True)

def run(script):
    path = here / script
    exec(compile(path.read_text(), str(path), 'exec'), globals())
def memory():
    sync()
    print([torch.cuda.mem_get_info(d)[0]//2**20 for d in (0,1)])
run('experiments/draft/test_mtp.py')
run('experiments/draft/verify.py')
from experiments.long.needle import needle,generate
memory()
