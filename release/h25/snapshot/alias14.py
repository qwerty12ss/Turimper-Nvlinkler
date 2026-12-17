"""C12 inside the original 96 MiB D7 allocation, excluding all mutable row addresses."""
from pathlib import Path
import ctypes as C
import torch

D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(D/'libalias14.so'))
project=lib.alias14
project.argtypes=[I]+[P]*6
project.restype=I
codec=lib.place14
codec.argtypes=[I]+[P]*9
codec.restype=I
def stream():return torch.cuda.current_stream().cuda_stream
def validate(w):
    assert w.shape==(124160,2048) and w.is_contiguous() and w.dtype==torch.float16
    bad=torch.zeros(1,device=w.device,dtype=torch.int32)
    rc=codec(3,w.data_ptr(),None,None,bad.data_ptr(),None,None,None,None,stream())
    if rc:raise RuntimeError(('H12 alias14 validate',rc))
    if int(bad.item()):raise RuntimeError('D7 exponent range not lossless for this checkpoint')
def decompress(packed,flags,offsets):
    out=packed.new_empty((24576,2048))
    rc=codec(1,packed.data_ptr(),out.data_ptr(),flags.data_ptr(),None,None,None,None,offsets.data_ptr(),stream())
    if rc:raise RuntimeError(('H12 alias14 decoder',rc))
    return out
def launch(variant,x,packed,flags,offsets):
    assert x.shape==(7,2048) and x.dtype==torch.float16 and x.is_contiguous()
    assert packed.shape==(24576,2048) and packed.dtype==torch.float16 and packed.is_contiguous()
    assert flags.shape==(24576,) and flags.dtype==torch.int16 and flags.is_contiguous()
    assert offsets.shape==(6144,) and offsets.dtype==torch.int32 and offsets.is_contiguous()
    y=x.new_empty((7,24576))
    rc=project(variant,x.data_ptr(),packed.data_ptr(),flags.data_ptr(),y.data_ptr(),offsets.data_ptr(),stream())
    if rc:raise RuntimeError(('H12 alias14 projection',rc))
    return y
def install(d7,variant=None):
    from stage13 import DynamicHead
    class DynamicAlias(DynamicHead):
        def enable(self):
            self.finish0=self.api.finish
            self.api.finish=self.finish
            self.dense=True
            super().enable()

        @torch.inference_mode()
        def restore(self):
            if self.packed is not None and not self.dense:
                d=self.api
                assert d.slim.data_ptr()==self.packed.data_ptr()
                torch.index_select(d.head_weight,0,d.chosen,out=d.slim)
                self.dense=True

        def place(self,slots=None):
            d=self.api
            assert d.slim.data_ptr()==self.packed.data_ptr() and d.head_weight.data_ptr()!=self.packed.data_ptr()
            assert d.chosen.shape==(24576,) and d.chosen.dtype==torch.int32 and d.chosen.is_contiguous()
            if slots is not None:
                assert slots.shape==(512,) and slots.dtype==torch.int32 and slots.is_contiguous()
            bad=torch.zeros(1,device=d.chosen.device,dtype=torch.int32)
            rc=codec(0,d.head_weight.data_ptr(),self.packed.data_ptr(),self.flags.data_ptr(),
                     bad.data_ptr(),slots.data_ptr() if slots is not None else None,
                     d.chosen.data_ptr(),None,self.offsets.data_ptr(),stream())
            if rc:raise RuntimeError(('H12 alias14 place',rc))
            self.dense=False
            if int(bad.item()):raise RuntimeError('D7 dynamic C12 packing failed')

        def init(self,w,rank):
            self.init0(w,rank)
            d=self.api
            if d.method<0 and self.packed is None:
                assert not torch.cuda.is_current_stream_capturing() and d.N==24576
                validate(w)
                assert d.slim.shape==(24576,2048) and d.slim.is_contiguous() and d.slim.dtype==torch.float16
                self.packed=d.slim
                self.flags=torch.empty((24576,),dtype=torch.int16,device=w.device)
                self.previous=torch.empty((512,),dtype=torch.int32,device=w.device)
                self.offsets=torch.empty((6144,),dtype=torch.int32,device=w.device)
                self.place()
                print('H12 alias14 head initialized',rank,self.variant,flush=True)
        def bind(self,x,w,rank):
            d=self.api
            self.init(w,rank)
            if d.method<0 and not self.dense:
                if x.shape==(7,2048) and x.dtype==torch.float16 and x.is_contiguous():
                    return launch(self.variant,x,self.packed,self.flags,self.offsets)
                return torch.nn.functional.linear(x,d.head_weight.index_select(0,d.chosen))
            return self.bind0(x,w,rank)

        def prepare(self,req):
            d=self.api
            self.restore()
            out=self.prepare0(req)
            if d.mode in ('F','P','Q') and d.method<0:
                self.place(d.slots if d.updating else None)
                if d.updating:torch.index_select(d.chosen,0,d.slots,out=self.previous)
            return out

        def learn(self,tokens,count):
            d=self.api
            out=self.learn0(tokens,count)
            if d.updating and d.method<0:
                assert not self.dense and d.slots.shape==(512,) and d.slots.dtype==torch.int32
                rc=codec(2,d.head_weight.data_ptr(),self.packed.data_ptr(),self.flags.data_ptr(),
                         None,d.slots.data_ptr(),d.chosen.data_ptr(),self.previous.data_ptr(),
                         self.offsets.data_ptr(),stream())
                if rc:raise RuntimeError(('H12 alias14 update',rc))
            return out

        def finish(self):
            self.restore()
            return self.finish0()

    if variant is None:variant=int((D/'alias14.choice').read_text())
    obj=DynamicAlias(d7,variant)
    obj.enable()
    return obj
