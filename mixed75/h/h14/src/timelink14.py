"""Independent CUPTI activity collection. No counter replays; never run inside speed trials."""
import ctypes as C,time,torch
from pathlib import Path
src=Path(__file__).parent
out=Path((src/'trace14dir').read_text().strip())
assert out.parent==Path('/dev/shm') and out.is_dir()
C.CDLL(str(Path('/opt/vllm-2080ti/venv/lib/python3.12/site-packages')/'nvidia/cu13/lib/libcupti.so.13'),mode=C.RTLD_GLOBAL)
trace=C.CDLL(str(src/'trace14.so'))
trace.begin_trace.argtypes=[C.c_char_p,C.c_char_p]
trace.end_trace.restype=None
stamp=C.CDLL('libcupti.so.13').cuptiGetTimestamp
stamp.argtypes=[C.POINTER(C.c_uint64)]
def clocks():
    data=[]
    for i in range(32):
        t=C.c_uint64()
        a=time.monotonic_ns()
        assert stamp(C.byref(t))==0
        b=time.monotonic_ns()
        data.append((b-a,t.value-(a+b)//2))
    return min(data)
def begin(tag,rank):
    global name,pre
    name=tag+'-tp'+str(rank)
    torch.cuda.synchronize()
    assert trace.begin_trace(bytes(out),name.encode())
    pre=clocks()
def finish():
    torch.cuda.synchronize()
    post=clocks()
    trace.end_trace()
    (out/(name+'.clk')).write_text(' '.join(str(x) for x in (*pre,*post)))
    print('H14 CUPTI',name,pre,post,flush=True)
