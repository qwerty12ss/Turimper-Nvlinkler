"""H11 post-softmax selection. Native operation retained for every other shape."""
from pathlib import Path
import ctypes as C, torch, json
here=Path(__file__).parent
P=C.c_void_p;I=C.c_int
_libs={}
def load(k):
    if k not in _libs:
        dll=C.CDLL(str(here/f'select7_{k}.so'))
        dll.top8.argtypes=[P,P,P,P,I,P,I,P];dll.top8.restype=I
        _libs[k]=dll
    return _libs[k]
def launch(lib,v,x,p,ids,src,normalize,pad=None):
    rc=lib.top8(x.data_ptr(),p.data_ptr(),ids.data_ptr(),src.data_ptr(),int(normalize),
                pad.data_ptr() if pad is not None else None,v,torch.cuda.current_stream().cuda_stream)
    if rc!=0:raise RuntimeError('H11 Top-8 launch '+str(rc))
_installed=None
def try_top7(x,p,ids,src,normalize,pad):
    global _installed
    if not (x.is_cuda and x.dtype==torch.float16 and x.shape==(8,256) and x.is_contiguous()
            and p.dtype==torch.float32 and ids.dtype==src.dtype==torch.int32
            and all(a.shape==(8,8) and a.device==x.device and a.is_contiguous() for a in (p,ids,src))
            and (pad is None or (pad.is_contiguous() and pad.device==x.device and pad.dtype==torch.bool and pad.numel()>=8))):
        return False
    from vllm.h12route import produce
    if produce(x,p,ids,src,normalize,pad):
        return True
    if _installed is None:
        k,v=(here/'select7.choice').read_text().strip().split('_')
        _installed=load(k),int(v)
        print('H11 router top8 K7',k,v,'renorm',normalize,flush=True)
    launch(*_installed,x,p,ids,src,normalize,pad)
    return True
