"""Private SM75 Qwen4 TP=2 K7 variant. Calls use PyTorch's current stream."""
import ctypes as ct
from pathlib import Path
import torch
lib=ct.CDLL(str(Path(__file__).resolve().with_name('libmixed2.so')))
P,I=ct.c_void_p,ct.c_int
lib.prepare13.argtypes=[P]*5
lib.w13.argtypes=[P]*3+[I]+[P]*8+[I,P]
h12mem=ct.CDLL(str(Path(__file__).resolve().with_name('h12_mem.so')))
h12mem.w13x.argtypes=h12mem.w2x.argtypes=[P]*3+[I]+[P]*8+[I,P]
h12sum=ct.CDLL(str(Path(__file__).resolve().with_name('h12_sum.so')))
h12sum.sum12_launch.argtypes=[P]*7+[I,P]
h12rate=ct.CDLL(str(Path(__file__).resolve().with_name('h12_rate.so')))
h12rate.w13rate.argtypes=[P]*3+[I]+[P]*8+[I,P]
print('H12 MoE upgrade over 22128/3/6',{'top': 138, 'joint': 838, 'rate': 111},flush=True)
h12_combine=ct.CDLL(str(Path(__file__).resolve().with_name('h12_combine.so')))
h12_combine.grouped_call.argtypes=[P]*3+[I]+[P]*9+[I,P]
h12_pairmix=ct.CDLL(str(Path(__file__).resolve().with_name('h12_pairmix.so')))
import hashlib as _h13_hash
if _h13_hash.sha256(Path(__file__).with_name("h12_pairmix.so").read_bytes()).hexdigest() != "ef0ecde8e237b649fb3428b1756fcd9b8a0193cde75487d5d4eb10e17ebece7b":
    raise RuntimeError("H13 W13 library does not match the offline build")
print("H13 W13 register cap 64, paired13=110001 W2=111182",flush=True)
h12_pairmix.paired13.argtypes=[P]*3+[I]+[P]*9+[I,P]
h12_pairmix.paired2.argtypes=[P]*3+[I]+[P]*9+[I,P]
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
 assert split==4
 rc=h12rate.w13rate(plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,*(a.data_ptr() for a in args),111,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('mix13',rc))
lib.w2.argtypes=[P]*3+[I]+[P]*8+[I,P]
lib.combine.argtypes=[P]*6
def down(plan,mapped,off,x,w8,s8,weights,prob,out,variant):
 w4,s4,g=weights[-3:]
 assert x.shape==(64,256) and x.dtype==s8.dtype==out.dtype==torch.float16
 assert w8.shape==(256,16,8192) and s8.shape==(256,2,2048)
 assert w4.shape[1:]==(16,4096) and s4.shape[1:]==(16,2048) and s4.element_size()==1
 assert g.dtype==prob.dtype==torch.float32 and prob.shape==(8,8) and out.shape==(8,2048)
 args=(x,w8,s8,w4,s4,g,prob,out)
 assert all(u.is_contiguous() and u.is_cuda for u in args)
 assert variant==21
 rc=h12_pairmix.paired2(plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,*(a.data_ptr() for a in args),None,111182,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('mix2',rc))
def combine(ids,fmt,prob,y,out,logical,count):
 assert out.shape==(8,2048) and out.dtype==torch.float16 and out.is_contiguous()
 assert logical.dtype==ids.dtype==count.dtype==torch.int32 and logical.is_contiguous()
 assert count.numel()>=6 and y.data_ptr()%8==out.data_ptr()%8==0
 rc=h12sum.sum12_launch(*(a.data_ptr() for a in (ids,fmt,logical,count,prob,y,out)),22128,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('sum8',rc))

h12merge=ct.CDLL(str(Path(__file__).resolve().with_name('h12_merge.so')))
h12merge.merge13_call.argtypes=[P]*3+[I]+[P]*9+[I,P]
def h12merged(plan,mapped,off,x,w8,s8,weights,act):
 w4,s4,g=weights[:3]
 assert x.shape==(8,2048) and act.shape==(64,256) and x.dtype==act.dtype==s8.dtype==torch.float16
 assert w8.shape==(256,128,2048) and s8.shape==(256,16,512) and w4.shape[1:]==(128,1024) and s4.shape[1:]==(128,512) and s4.element_size()==1
 assert g.dtype==torch.float32 and mapped.dtype==torch.int32 and plan[1].numel()>=6
 args=(x,w8,s8,w4,s4,g,act)
 assert all(u.is_contiguous() and u.is_cuda and u.device==x.device for u in args)
 rc=h12_pairmix.paired13(plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,*(a.data_ptr() for a in args),None,None,110001,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('H12 merge13',rc))
