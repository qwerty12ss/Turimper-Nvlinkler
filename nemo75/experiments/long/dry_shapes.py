"""Standalone projection-only checks on two reserved cards."""
import os,sys,atexit,time,json
from pathlib import Path
from contextlib import ExitStack
here=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(here),str(here.parents[1]/'local-model-router')]
import gpu_priority as priority
pair=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(pair)==2 and all(u.startswith("GPU-") for u in pair)
lease=ExitStack()
atexit.register(lease.close)
lease.enter_context(priority.acquire(pair, priority.ROUTER, "Turimper GEMM", 120))
lease.enter_context(priority.mining_pause(pair))
from engine import torch, STATE, sync
torch.backends.cuda.preferred_blas_library("cublaslt")
def run(path):
    exec(compile((here/path).read_text(),path,'exec'),globals())
if len(sys.argv)>1:
    for s in sys.argv[1:]:run(s)
else:run('experiments/long/shape_check.py')
