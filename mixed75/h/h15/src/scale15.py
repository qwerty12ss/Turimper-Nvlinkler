"""Repair just the rows not covered by H14's validated live LRU mapping."""
import ctypes as C
from pathlib import Path
import torch

class Layer(C.Structure):
    _fields_ = [(name,C.c_void_p) for name in ("src13","src2","dst13","dst2")] + [
        ("offset", C.c_int), ("count", C.c_int)]
Plan = Layer * 40
lib = C.CDLL(str(Path(__file__).with_name('libscale15.so')))
lib.prepare15.argtypes = [C.POINTER(Plan)]
lib.repair15.argtypes = [C.POINTER(Plan), C.c_void_p, C.c_void_p]

def bind(single):
    p = single.p
    order = single.plan_gpu
    if (order.dtype != torch.int32 or tuple(order.shape) != (40,1792)
            or not order.is_contiguous() or order.device != p.meta.device
            or torch.cuda.current_device() != order.device.index
            or torch.cuda.is_current_stream_capturing()):
        return None
    plan = Plan()
    for l in range(40):
        off = p.offset[l]
        n = int(single.caps[l])
        if off != (28 if l == 39 else 0) or n != p.layout['cap'][l]:
            return None
        src, dst = [], []
        for j,key in enumerate(('w13_weight_scale','w2_weight_scale')):
            a,b = p.scales[l,key],p.banks[l][key]
            if (a.device.type != "cpu" or b.device != order.device or a.dtype != b.dtype
                or a.shape != b.shape or b.shape[0] != 256 or b.nbytes != (4194304 >> j)
                or not a.is_contiguous() or not b.is_contiguous()
                or (a.data_ptr() | b.data_ptr()) & 15):
                return None
            src.append(a.data_ptr())
            dst.append(b.data_ptr())
        plan[l] = Layer(*src,*dst,off,n)
    # Check every pointer before scheduling the first write.
    return plan if lib.prepare15(C.byref(plan)) == 0 else None

def repair(plan,order,stream):
    rc = lib.repair15(C.byref(plan),order.data_ptr(),stream)
    if rc:
        raise RuntimeError(f"scale repair failed, CUDA {rc}")
