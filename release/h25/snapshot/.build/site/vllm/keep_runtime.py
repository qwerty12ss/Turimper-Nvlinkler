"""Checked ABI adapter for the installed SM75 Seppia cache bridge."""
import ctypes as ct
from pathlib import Path
import hashlib
P=ct.c_void_p
I=ct.c_int
Z=ct.c_size_t
RUNTIME_SHA='34cbdeb649c576e67613b160e2f72a998bf9318bcea530f9f241bcddbb6e61d2'
def op(dll,key,args):
    v=getattr(dll,key);v.argtypes=args;v.restype=I;return v
class Keep:
    def __init__(self,fused,runtime):
        self.dll=ct.CDLL(str(fused))
        self.runtime=runtime
        assert hashlib.sha256(Path(runtime._name).read_bytes()).hexdigest()==RUNTIME_SHA
        self.api=tuple(ct.cast(getattr(runtime,key),P).value for key in (
            '_ZN6seppia7kernels3moe5cache4bindEPvii',
            '_ZN6seppia7kernels3moe5cache5remapERKNS2_5TableEPKiiPiP11CUstream_st',
            '_ZN6seppia7kernels3moe5cache4fillERKNS2_5TableEiP11CUstream_st'))
        self.setup=op(self.dll,'keep_bind',[I,P,I,P,P,P,P,P,P])
        self.ref=op(self.dll,'keep_ref',[I,P,P,P])
        self.fill=op(self.dll,'keep_fill',[I,P])
        self.call=op(self.dll,'keep_call',[P]*4+[I]+[P]*7+[I,I,P,I,P])
    def bind(self,l,meta,slots,src,dst):
        assert len(src)==len(dst)==4 and 64<=slots<=256
        strides=[a.stride(0)*a.element_size() for a in src]
        assert strides==[1048576,524288,16384,8192]
        # First two tensors may be vLLM UVA views. CUDA checks mapped host storage below.
        assert all(a.is_contiguous() and a.size(0)==256 for a in src)
        assert all(d.is_contiguous() and d.is_cuda and d.size(0)>=slots and
                   d.stride(0)*d.element_size()==n for d,n in zip(dst,strides))
        assert meta.is_cuda and meta.is_contiguous() and meta.numel()*meta.element_size()>=8192
        a,b=((P*4)(*(item.data_ptr() for item in group)) for group in (src,dst))
        rc=self.setup(l,meta.data_ptr(),slots,a,b,(Z*4)(*strides),*self.api)
        if rc:raise RuntimeError(('H12 metadata mirror',l,rc))
    def pool(self,p):
        for l in range(1,39):
            src=[p.banks[l][k] for k in ('w13_weight','w2_weight')]+[p.scales[l,k] for k in ('w13_weight_scale','w2_weight_scale')]
            dst=list(p.decode[l])
            off=p.offset[l];n=p.layout['cap'][l]
            dst.extend(p.banks[l][k][off:off+n] for k in ('w13_weight_scale','w2_weight_scale'))
            self.bind(l,p.meta[l],n,src,dst)
