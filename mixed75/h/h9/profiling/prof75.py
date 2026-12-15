from pathlib import Path
import ctypes as c, torch, time, numpy as np
root=Path(__file__).resolve().parent
markers=c.CDLL(str(root/'.build/markers.so'))
markers.mark.argtypes=[c.c_int,c.c_void_p]
markers.mark.restype=None
prof=c.CDLL(str(root/'.build/trace.so'))
prof.begin_trace.argtypes=[c.c_char_p,c.c_char_p]
prof.end_trace.restype=None
markers.record_end.argtypes=[c.c_void_p]
def prime():
 mode=prof.begin_trace(bytes(root/'traces'),b'prime')
 print("Prime CUPTI",mode,flush=True)
 if mode:prof.end_trace()
enabled=live=False
def mark(i):
 markers.mark(i,torch.cuda.current_stream().cuda_stream)
def begin(tp,n):
 global rank,name,enabled,host,count
 rank=tp
 enabled=n>=120000
 if not enabled:return
 name=f'full{n//1024}-tp{tp}'
 host=[];count=0
 torch.cuda.synchronize()
 assert markers.record_begin()==0
 ok=prof.begin_trace(bytes(root/'traces'),name.encode())
 print('CUPTI FULL start',name,n,ok,time.time_ns(),flush=True)
 assert ok
def store(current):
 global count
 count+=1
def tick():
 if not enabled:return
 import k7_routes as r
 pp=r.pool.hot.live
 idx=r.borrow.calls if pp else count
 host.append((pp,idx,time.time_ns(),time.monotonic_ns(),r.remaining))
 mark(15)
def finish():
 global enabled
 if not enabled:return
 enabled=False
 mark(15)
 torch.cuda.synchronize()
 prof.end_trace()
 buf=np.empty((2097152,2),dtype=np.uint64)
 n=markers.record_end(buf.ctypes.data)
 print('CUPTI FULL end',name,n,len(host),time.time_ns(),flush=True)
 if n>0:np.save(root/'traces'/(name+'.npy'),buf[:n])
 np.save(root/'traces'/(name+'-host.npy'),np.asarray(host,dtype=np.int64))
