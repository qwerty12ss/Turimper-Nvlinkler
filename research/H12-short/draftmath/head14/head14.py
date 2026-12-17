"""Lossless 12+1/128 bit storage for the mutable D7 draft vocabulary only."""
from pathlib import Path
import ctypes as C
import torch

D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(D/'libhead14.so'))
project=lib.head14
project.argtypes=[I]+[P]*5
project.restype=I
codec=lib.store14
codec.argtypes=[I,P,P,P,I]+[P]*5
codec.restype=I
def stream():return torch.cuda.current_stream().cuda_stream
def encode(w,packed=None,flags=None):
    n=w.shape[0]
    assert n in (24576,124160) and w.shape==(n,2048) and w.is_contiguous() and w.dtype==torch.float16
    if packed is not None:
        assert packed.shape==(n,1536) and packed.dtype==w.dtype and packed.is_contiguous()
        assert flags.shape==(n,) and flags.dtype==torch.int16 and flags.is_contiguous()
    bad=torch.zeros(1,device=w.device,dtype=torch.int32)
    rc=codec(0,w.data_ptr(),packed.data_ptr() if packed is not None else None,
             flags.data_ptr() if flags is not None else None,n,bad.data_ptr(),None,None,None,stream())
    if rc:raise RuntimeError(('H12 C12 encoder',rc))
    if int(bad.item()):raise RuntimeError('D7 exponent range not lossless for this checkpoint')
def decompress(packed,flags):
    out=packed.new_empty((len(packed),2048))
    rc=codec(1,packed.data_ptr(),out.data_ptr(),flags.data_ptr(),len(packed),None,None,None,None,stream())
    if rc:raise RuntimeError(('H12 C12 decoder',rc))
    return out
def update(w,packed,flags,slots,ids,previous):
    assert w.shape==(24576,2048) and w.is_contiguous() and w.dtype==torch.float16
    assert packed.shape==(24576,1536) and packed.is_contiguous() and packed.dtype==torch.float16
    assert flags.shape==(24576,) and flags.is_contiguous() and flags.dtype==torch.int16
    assert slots.numel()==previous.numel()==512 and ids.numel()==24576
    assert all(t.device==w.device and t.is_contiguous() and t.dtype==torch.int32 for t in (slots,ids,previous))
    rc=codec(2,w.data_ptr(),packed.data_ptr(),flags.data_ptr(),24576,None,slots.data_ptr(),
             ids.data_ptr(),previous.data_ptr(),stream())
    if rc:raise RuntimeError(('H12 C12 update',rc))
def launch(variant,x,packed,flags):
    assert x.shape==(7,2048) and x.dtype==torch.float16 and x.is_contiguous()
    assert packed.shape==(24576,1536) and packed.dtype==torch.float16 and packed.is_contiguous()
    assert flags.shape==(24576,) and flags.dtype==torch.int16 and flags.is_contiguous()
    y=x.new_empty((7,24576))
    rc=project(variant,x.data_ptr(),packed.data_ptr(),flags.data_ptr(),y.data_ptr(),stream())
    if rc:raise RuntimeError(('H12 C12 projection',rc))
    return y
def install(d7,variant=None):
    from stage13 import DynamicHead
    class DynamicHead14(DynamicHead):
        def init(self,w,rank):
            self.init0(w,rank)
            d=self.api
            if d.method<0 and self.packed is None:
                assert not torch.cuda.is_current_stream_capturing() and d.N==24576
                encode(w)
                self.packed=d.slim.new_empty((24576,1536))
                self.flags=torch.empty((24576,),dtype=torch.int16,device=w.device)
                self.previous=torch.empty((512,),dtype=torch.int32,device=w.device)
                encode(d.slim,self.packed,self.flags)
                print('H12 C12 head initialized',rank,self.variant,flush=True)
        def bind(self,x,w,rank):
            d=self.api
            self.init(w,rank)
            if d.method<0 and x.shape==(7,2048) and x.dtype==torch.float16 and x.is_contiguous():
                return launch(self.variant,x,self.packed,self.flags)
            return self.bind0(x,w,rank)
        def prepare(self,req):
            d=self.api
            out=self.prepare0(req)
            if d.mode in ('F','P') and d.method<0:
                encode(d.slim,self.packed,self.flags)
                if d.updating:
                    assert d.slots.shape==(512,)
                    torch.index_select(d.chosen,0,d.slots,out=self.previous)
            return out
        def learn(self,tokens,count):
            d=self.api
            out=self.learn0(tokens,count)
            if d.updating and d.method<0:
                update(d.slim,self.packed,self.flags,d.slots,d.chosen,self.previous)
            return out
    if variant is None:variant=int((D/'head14.choice').read_text())
    obj=DynamicHead14(d7,variant)
    obj.enable()
    return obj
