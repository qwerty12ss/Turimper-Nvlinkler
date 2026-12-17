"""Private SM75 hooks. All device addresses for the graph remain stable."""
from pathlib import Path
import ctypes as C
import torch as t
import numpy as np
from h22_fit import ROW,SHAPES,BITS
P=C.c_void_p
I=C.c_int
def check(rc):
    if rc:raise RuntimeError(('H22 CUDA',rc))
def ptr(x):
    return x.data_ptr() if x is not None else None
def stream():return t.cuda.current_stream().cuda_stream
def msize(bits):return sum(int(np.prod(shape)) for k,shape in SHAPES.items() if bits&BITS[k])
class Hooks:
    def __init__(self,primary,so=None):
        assert t.cuda.get_device_capability()==(7,5)
        self.lib=C.CDLL(str(so or Path(__file__).with_name('h22.so')))
        self.lib.att22.argtypes=[P]*5
        self.lib.gate22.argtypes=[P,P,P,I,P]
        self.lib.pre22.argtypes=[P]*5
        self.lib.down22.argtypes=[P,P,I]+[P]*6
        self.lib.norm22.argtypes=[P]*4+[I,P]
        self.lib.top22.argtypes=[P]*5+[I,P]
        self.lib.emit22.argtypes=[P]*7
        self.acc=t.zeros((8,8),dtype=t.float32,device='cuda')
        self.record=t.zeros(ROW.itemsize,dtype=t.uint8,device='cuda') if primary else None
        self.params=t.zeros(65552,dtype=t.uint8,device='cuda')
        self.flag=self.params[:4].view(t.int32)
        self.A,self.B=self.params[16:].view(t.half).view(2,8,2048)
        self.origin=None
    def weights(self,p,c):
        assert p.dtype==c.dtype==t.half and p.shape==(256,2048) and c.shape==(2,2048)
        assert p.is_contiguous() and c.is_contiguous()
        self.p=p.detach()
        self.c=c.detach()
        self.origin=(p.detach().cpu().contiguous().pin_memory(),c.detach().cpu().contiguous().pin_memory())
    def inner(self,c,w):
        import p13
        assert c.shape==(2,2048) and w.shape==(512,1664)
        self.I=c.detach()
        self.J,self.D=w.detach().chunk(2)
        self.inner_origin=[v.cpu().pin_memory() for v in (self.D,self.I,self.J)]
        self.loaded=0
        # The two 256-row halves have independent sets of 16-row P13 tiles.
        for part in (self.J,self.D):
            assert t.equal(part,p13.pack(p13.unpack(part)))
    def early(self,n,k,rank):
        assert n.dtype==k.dtype==t.half and n.shape==(2048,) and k.shape==(2,2048)
        assert rank in (0,1) and n.is_contiguous() and k.is_contiguous()
        self.rank=rank
        self.N=n.detach();self.T=k.detach()
        self.G=t.ones((2,6144),device=n.device,dtype=t.half)
        self.inner_origin.extend([v.cpu().pin_memory() for v in (self.N,self.T,self.G)])
    def attention(self,a,r):
        if self.record is None:return
        assert a.shape==r.shape==(8,2048) and a.dtype==t.half and r.dtype==t.int16
        assert a.is_contiguous() and r.is_contiguous()
        check(self.lib.att22(ptr(self.params),ptr(self.record),ptr(a),ptr(r),stream()))
    def gating(self,gu):
        assert gu.shape==(8,6144) and gu.dtype==t.half and gu.is_contiguous()
        check(self.lib.gate22(ptr(self.params),ptr(self.G),ptr(gu),self.rank,stream()))
    def pre(self,x,coeff):
        if self.record is None:return
        assert x.shape==(8,2048) and coeff.shape==(8,2,2,128) and x.dtype==coeff.dtype==t.half
        assert x.is_contiguous() and coeff.is_contiguous()
        check(self.lib.pre22(ptr(self.record),ptr(self.params),ptr(x),ptr(coeff),stream()))
    def install(self,bits,wire,enable=True):
        assert not t.cuda.is_current_stream_capturing()
        if bits:
            assert wire.dtype==t.half and wire.ndim==1 and wire.numel()==msize(bits) and wire.is_contiguous()
            if wire.device.type=='cpu' and not wire.is_pinned():wire=wire.pin_memory()
            start=0
            self.loaded=bits
            for k,v in zip(SHAPES,(self.p,self.c,self.A,self.B,self.D,self.I,self.J,self.N,self.T,self.G)):
                if not bits&BITS[k]:continue
                size=int(np.prod(SHAPES[k]))
                piece=wire[start:start+size].view(SHAPES[k])
                if k in ('D','J'):
                    import p13
                    piece=p13.pack(piece.to(v.device,non_blocking=True))
                if k=='A':piece=piece.T.contiguous()
                v.copy_(piece,non_blocking=True)
                start+=size
            assert start==wire.numel()
        self.flag.fill_(bits if enable else 0)
    def restore(self):
        self.flag.zero_()
        for k,w,base in zip(('P','C','D','I','J','N','T','G'),(self.p,self.c,self.D,self.I,self.J,self.N,self.T,self.G),(*self.origin,*self.inner_origin)):
            if self.loaded&BITS[k]:w.copy_(base,non_blocking=True)
        self.loaded=0
    def down(self,y,coef,scales=None):
        assert y.shape==(8,2048) and y.is_contiguous() and y.dtype==t.float16
        assert coef.shape==(8,2,128) and coef.stride()[1:]==(128,1) and coef.dtype==t.float16
        if scales is not None:assert scales.dtype==t.float32 and scales.numel()==8 and scales.is_contiguous()
        out=t.empty_like(y)
        check(self.lib.down22(ptr(y),ptr(coef),coef.stride(0),ptr(out),ptr(self.params),ptr(self.acc),ptr(self.record),ptr(scales),stream()))
        return out
    def norm(self,state,h):
        if self.record is None:return
        assert state.shape==h.shape==(8,2048) and state.dtype in (t.float32,t.int16) and h.dtype==t.half
        assert state.is_contiguous() and h.is_contiguous()
        check(self.lib.norm22(ptr(self.record),ptr(self.params),ptr(state),ptr(h),int(state.dtype==t.int16),stream()))
    def top(self,ids,unary,anchor):
        if self.record is None:return
        assert ids.dtype==t.int32 and unary.dtype==t.float32 and ids.numel()==unary.numel()==112
        assert ids.is_contiguous() and unary.is_contiguous() and anchor.dtype in (t.int64,t.int32)
        check(self.lib.top22(ptr(self.record),ptr(self.params),ptr(ids),ptr(unary),ptr(anchor),anchor.element_size(),stream()))
    def emit(self,gold,path,count,teacher,dst):
        assert self.record is not None and gold.dtype==path.dtype==count.dtype==t.int32
        assert gold.numel()==path.numel()==8 and count.numel()==1 and all(x.is_contiguous() for x in (gold,path,count))
        if teacher is not None:
            assert teacher.shape==(8,2048) and teacher.dtype==t.half and teacher.is_contiguous()
        check(self.lib.emit22(ptr(self.record),ptr(gold),ptr(path),ptr(count),ptr(teacher),dst,stream()))

class Ring:
    """One TP rank, two 16-row device segments and bounded CPU destinations."""
    segment=16
    def __init__(self,op):
        assert op.record is not None
        self.op=op
        self.func=op.lib.store_window22
        self.func.argtypes=[P]*6+[I,P]
        self.temp=t.empty((2,self.segment*ROW.itemsize),device='cuda',dtype=t.uint8)
        self.copy=t.cuda.Stream()
        self.flight=[None,None]
        self.reset(7)
    def reset(self,bits):
        for e in self.flight:
            if e is not None:e.synchronize()
        self.flight=[None,None]
        self.deep=bool(bits&510)
        self.width=ROW.itemsize if bits&192 else ROW.fields['r'][1] if self.deep else ROW.fields['teacher'][1]
        self.n=0
        self.segment_id=0
    def add(self,gold,path,count,teacher):
        if self.deep:
            if not (teacher is not None and teacher.shape==(8,2048) and teacher.is_contiguous() and teacher.dtype==t.half and teacher.data_ptr()%16==0):
                raise ValueError('bad teacher shape/type/alignment')
        else:teacher=None
        assert gold.numel()==path.numel()==8 and count.numel()==1 and gold.dtype==count.dtype==path.dtype==t.int32
        assert gold.is_contiguous() and path.is_contiguous()
        assert self.n<self.segment
        k=self.segment_id%2
        if self.n==0 and self.flight[k] is not None:
            t.cuda.current_stream().wait_event(self.flight[k])
        dst=self.temp.data_ptr()+k*self.temp.stride(0)+self.n*self.width
        check(self.func(ptr(self.op.record),ptr(gold),ptr(path),ptr(count),ptr(teacher),dst,self.width,stream()))
        self.n+=1
    def flush(self,host):
        assert host.dtype==t.uint8 and host.is_pinned() and host.is_contiguous()
        k=self.segment_id%2
        length=self.n*self.width
        assert self.n and host.numel()>=length
        self.copy.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(self.copy):
            host[:length].copy_(self.temp[k,:length],non_blocking=True)
            e=t.cuda.Event()
            e.record()
        self.flight[k]=e
        self.segment_id+=1
        self.n=0
        return e
    def unpack(self,host,n):
        return np.ndarray((n,),dtype=ROW,buffer=host.numpy(),strides=(self.width,))
