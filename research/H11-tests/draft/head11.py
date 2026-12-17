from pathlib import Path
import ctypes as C
import torch

P=C.c_void_p
lib=C.CDLL(str(Path(__file__).with_name('libhead11.so')))
lib.pack11.argtypes=[P]*7
lib.dot11.argtypes=[P]*6+[C.c_int,P]

class Coarse:
    def __init__(self,w,ids,tile=2,budget=64):
        assert w.shape==(24576,2048) and ids.shape==(24576,) and w.dtype==torch.float16
        assert w.is_contiguous() and w.is_cuda and ids.is_contiguous() and ids.dtype==torch.int32
        assert tile in (1,2,4,8) and budget in (32,64,128)
        self.tile=tile; self.budget=budget
        d=w.device
        self.w=w;self.ids=ids
        self.q=torch.empty((24576,512),dtype=torch.int32,device=d)
        self.s=torch.empty((24576,),dtype=torch.float32,device=d)
        self.old=torch.empty_like(ids)
        self.x=torch.empty((8,512),dtype=torch.int32,device=d)
        self.sx=torch.empty((8,),dtype=torch.float32,device=d)
        self.refresh()
    def refresh(self,slots=None):
        if slots is not None:
            assert slots.numel()==512 and slots.is_contiguous() and slots.dtype==torch.int32
        rc=lib.pack11(self.w.data_ptr(),self.q.data_ptr(),self.s.data_ptr(),self.ids.data_ptr(),
                      slots.data_ptr() if slots is not None else None,self.old.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('pack11',rc))
    def coarse(self,x):
        assert x.shape==(7,2048) and x.dtype==torch.float16 and x.is_contiguous()
        y=x.new_empty((7,24576))
        rc=lib.dot11(x.data_ptr(),self.x.data_ptr(),self.sx.data_ptr(),self.q.data_ptr(),self.s.data_ptr(),
                     y.data_ptr(),self.tile,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('dot11',rc))
        return y
    def compute(self,x):
        from vllm.model_executor.layers.logits_processor import _topk
        y=self.coarse(x)
        _,ix=_topk(y,self.budget)
        # Re-evaluate only the selected rows, preserving local row order for ties.
        small=self.w.index_select(0,ix.reshape(-1))
        z=torch.nn.functional.linear(x,small).view(7,7,self.budget)
        exact=z.diagonal(dim1=0,dim2=1).transpose(0,1)
        return y.fill_(-torch.inf).scatter_(1,ix.long(),exact)

