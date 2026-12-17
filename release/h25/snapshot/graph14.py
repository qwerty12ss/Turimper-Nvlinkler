"""Isolated TP2, replay exact pointers, never mutate the active graph."""
from pathlib import Path
import ctypes as ct
import torch
import mixwrap
from torch.distributed import _symmetric_memory as sym
from vllm.distributed.parallel_state import get_tp_group
lib=ct.CDLL(str(Path(__file__).with_name('pair16.so')))
lib.paired13.argtypes=mixwrap.h12_pairmix.paired13.argtypes
split=False
handle=None
def prepare(key):
    import window18
    key=window18.capture(key)
    global split,handle,rank,local,peer,calls
    calls=0
    mixwrap.proj14=lib.paired13 if key in ('b','s') else mixwrap.h12_pairmix.paired13
    mixwrap.measure14=key
    mixwrap.n14=0
    split=key in ('U','V')
    if split and handle is None:
        local=sym.empty((8,5120),device=torch.device('cuda',torch.cuda.current_device()),dtype=torch.float16)
        handle=sym.rendezvous(local,get_tp_group().device_group)
        rank=handle.rank
        assert rank in (0,1)
        peer=handle.get_buffer(rank^1,(8,5120),local.dtype)
def report(key):
    import window18
    window18.report(key)
    key=window18.capture(key)
    print('H14 capture',key,'W13',mixwrap.n14,'PLE',calls,flush=True)
    if key in ('b','s'):assert mixwrap.n14==38,mixwrap.n14
    if key in ('U','V'):assert calls==1,calls
def project(self,x):
    global calls
    w=self.kv_proj.weight
    assert x.dtype==w.dtype==local.dtype and w.shape==(10240,2048)
    calls+=1
    torch.mm(x,w.narrow(0,5120*rank,5120).t(),out=local)
    handle.barrier()
    out=torch.cat((local,peer) if rank==0 else (peer,local),1)
    handle.barrier()
    return out
