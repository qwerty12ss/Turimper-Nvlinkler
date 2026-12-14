"""Private SM75 Qwen4 TP=2 K7 variant. Calls use PyTorch's current stream."""
import ctypes as ct
from pathlib import Path
import torch
lib=ct.CDLL(str(Path(__file__).resolve().with_name('libmixed2.so')))
P,I=ct.c_void_p,ct.c_int
lib.prepare13.argtypes=[P]*5
lib.w13.argtypes=[P]*3+[I]+[P]*8+[I,P]
def prepare(ids,fmt):
 assert ids.shape==(8,8) and ids.dtype==fmt.dtype==torch.int32 and ids.is_contiguous()
 tasks=ids.new_empty(64,4)
 count=ids.new_empty(1)
 rc=lib.prepare13(ids.data_ptr(),fmt.data_ptr(),tasks.data_ptr(),count.data_ptr(),torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('prepare13',rc))
 return tasks,count
def run(plan,mapped,off,x,w8,s8,weights,y8,y4,split=4):
 w4,s4,g=weights[:3]
 assert x.shape==(8,2048) and x.dtype==y8.dtype==y4.dtype==s8.dtype==torch.float16
 assert w8.shape==(256,128,2048) and s8.shape==(256,16,512) and w4.shape[1:]==(128,1024) and s4.shape[1:]==(128,512) and s4.element_size()==1
 assert g.dtype==torch.float32 and mapped.dtype==torch.int32 and y8.numel()==y4.numel()==32768
 args=(x,w8,s8,w4,s4,g,y8,y4)
 assert all(u.is_contiguous() and u.is_cuda for u in args)
 rc=lib.w13(plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,*(a.data_ptr() for a in args),split,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('mix13',rc))
lib.w2.argtypes=[P]*3+[I]+[P]*8+[I,P]
lib.combine.argtypes=[P]*6
def down(plan,mapped,off,x,w8,s8,weights,prob,out,variant):
 w4,s4,g=weights[-3:]
 assert x.shape==(64,256) and x.dtype==s8.dtype==out.dtype==torch.float16
 assert w8.shape==(256,16,8192) and s8.shape==(256,2,2048)
 assert w4.shape[1:]==(16,4096) and s4.shape[1:]==(16,2048) and s4.element_size()==1
 assert g.dtype==prob.dtype==torch.float32 and prob.shape==(8,8) and out.numel()==131072
 args=(x,w8,s8,w4,s4,g,prob,out)
 assert all(u.is_contiguous() and u.is_cuda for u in args)
 rc=lib.w2(plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,*(a.data_ptr() for a in args),variant,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('mix2',rc))
def combine(ids,fmt,prob,y,out):
 assert out.shape==(8,2048) and out.dtype==torch.float16 and out.is_contiguous()
 rc=lib.combine(*(a.data_ptr() for a in (ids,fmt,prob,y,out)),torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('sum8',rc))
