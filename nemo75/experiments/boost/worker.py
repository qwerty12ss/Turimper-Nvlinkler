"""Private SM75 experiment driver. Uses the Nano lease, with no public endpoint."""
from pathlib import Path
import atexit
import ctypes as C
from contextlib import ExitStack
import json
import os
import sys
import time

root = Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root.parents[1]/'local-model-router')]
import gpu_priority as priority
import engine
from engine import Engine, STATE, sync, torch
from service import load_profile
from batch.session import BatchedSession
from experiments.profile.integrated import NEW, fixed_input
from experiments.profile.generalization import HOLDOUT
from experiments.long.variety import context_question

lab=root/'experiments/boost'
out=STATE/'sprint'
out.mkdir(exist_ok=True)
lease=ExitStack()
atexit.register(lease.close)
pair=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(pair)==2 and all(u.startswith('GPU-') for u in pair)
lease.enter_context(priority.acquire(pair, priority.ROUTER, "Turimper Nano measurements", 120))
lease.enter_context(priority.mining_pause(pair))
for _ in range(90):
    if all(torch.cuda.mem_get_info(i)[0]>20.99*2**30 for i in (0,1)):break
    time.sleep(.5)
native=engine.native
if os.getenv('LAB_LIB'):
    engine.native=lambda:native(out/os.environ['LAB_LIB'])
m=Engine(profile=load_profile(root/'results/calibrated.json'),compact=31,slots=256,
         extended=True,accelerated=True,striped=True,paged=True,elastic=True,host_node=1,mtp_depth=5)
m.gather_blocks=0
m.share_min=32
m.share_limit=1024
m.prefetch_profile=load_profile(root/'results/documents.json')
s=BatchedSession(m,524288)
s.context=524288
s.default_policy=s.request_policy="cost"
s.extended_slots=272
s.decode_slots=int(os.getenv("LAB_SLOTS","0"))
s.wave_order=0
s.batch_maps=True
s.split_index=True
s.defer_growth=True
s.auto_slots=(328,320,344)
s.wave_chunk=6144
s.mid_chunk=8192
s.windowed_mtp=True
s.restore_slots=320
NEW[:]=HOLDOUT
for n in (128,3840,1337): s.ask(" x"*n,limit=16,reuse=False)
s.prefix=None
m.residency.before_prefill()
m.place(m.prefetch_profile)
m.reset()
m.clear_hist()
sync()
torch.cuda.empty_cache()
def load(name):
    path=lab/(name+'.py')
    exec(compile(path.read_text(),str(path),'exec'),globals())
def free():
    sync()
    return [int(torch.cuda.mem_get_info(d)[0]/2**20) for d in (0,1)]
def prompt(n,i=3):
    if n<=3840:return fixed_input(s,root,i,n)
    return context_question(s,root,n,i,(.02,.16,.29,.45,.56,.67,.78,.96)[i])[0]
print("worker ready",time.strftime('%T'),free(),flush=True)
for task in sys.argv[1:]:
    load(task)
