"""Shape-specific K7 FP16 row attention. Preserve v22 fallback for all other layouts."""
from pathlib import Path
import ctypes as C,json,torch
D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(D/'liblens15.so'))
pair=lib.lens_pair
pair.argtypes=[I,I]+[P]*10+[I]*5+[C.c_float,P]
pair.restype=I
last=lib.lens_end
last.argtypes=[I]+[P]*6+[I,I,P]
last.restype=I

def launch(qv,pv,q,k,v,table,lens,starts,o,m,s,scratch,gain):
    rc=pair(qv,pv,q.data_ptr(),k.data_ptr(),v.data_ptr(),table.data_ptr(),
            lens.data_ptr(),starts.data_ptr(),o.data_ptr(),m.data_ptr(),s.data_ptr(),
            scratch.data_ptr(),k.shape[1],k.stride(0),k.stride(1),q.stride(0),q.stride(1),
            gain,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('lens15 pair',rc))

def end(mode,y,o,m,s,lens,starts):
    rc=last(mode,y.data_ptr(),o.data_ptr(),m.data_ptr(),s.data_ptr(),
            lens.data_ptr(),starts.data_ptr(),y.stride(0),y.stride(1),
            torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('lens15 reduce',rc))

_selected=None
_announced=False

def selected():
    global _selected
    if _selected is None:
        _selected=json.loads((D/'lens15.choice').read_text())
    return _selected

def run(q,k,v,table,lens,starts,o,m,s,scratch,gain):
    global _announced
    # Called only after all v22 guards have passed.
    if k.shape[1]!=2304 or k.stride(1)!=256:return False
    qv,pv,_=selected()
    if not _announced:
        print('H12 lens15',selected(),q.device,flush=True)
        _announced=True
    launch(qv,pv,q,k,v,table,lens,starts,o,m,s,scratch,gain)
    return True

def finish(y,o,m,s,lens,starts):
    _,_,ev=selected()
    if (ev==0 or y.shape!=(8,8,128) or y.stride(-1)!=1 or y.dtype!=torch.float16
        or y.device!=o.device or y.stride(0)%4 or y.stride(1)%4 or y.data_ptr()%8):return False
    end(ev,y,o,m,s,lens,starts)
    return True
