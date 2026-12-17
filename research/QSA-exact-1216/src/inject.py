import os,ctypes as C,torch
from pathlib import Path
from vllm.distributed.parallel_state import get_tp_group
lib=C.CDLL(str(Path(__file__).with_name('capture.so')))
lib.initdump.argtypes=[C.c_char_p];lib.initdump.restype=C.c_int
lib.dump.argtypes=[C.c_int]*2+[C.c_void_p]*8+[C.c_int]*4+[C.c_void_p];lib.dump.restype=C.c_int
def start():
 rank=get_tp_group().rank_in_group
 assert not torch.cuda.is_current_stream_capturing() and rank in (0,1)
 path=Path(os.environ['RAW_RT'])/('tp%d.buf'%rank)
 rc=lib.initdump(os.fsencode(path));assert rc==0,rc
def save(win,q,k,t,v,z,r,keys,pos,tree):
 if win.arm not in ('B','S'):return
 l=win.count['realQK'];win.count['realQK']+=1
 rc=lib.dump(l,r,*(x.data_ptr() for x in (q,k,t,v,z,keys,pos,tree)),q.stride(1),k.stride(0),z.shape[1],k.shape[0],torch.cuda.current_stream().cuda_stream)
 assert rc==0,rc
