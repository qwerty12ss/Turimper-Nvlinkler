from pathlib import Path
import ctypes as C, torch
lib=C.CDLL(str(Path(__file__).with_name('pre9.so')))
I=C.c_int;P=C.c_void_p
lib.pre9.argtypes=[P,P,P,I,I,I,P]
_reported=False
def choose(s,v,o):
    global _reported
    assert s.dtype==torch.float32 and v.dtype==o.dtype==torch.int32
    assert s.is_contiguous() and o.is_contiguous() and o.shape==(len(s),512)
    rc=lib.pre9(s.data_ptr(),v.data_ptr(),o.data_ptr(),len(s),s.stride(0),max(1,v.stride(0)),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    if not _reported:
        print('H9 QSA pre9 active',flush=True)
        _reported=True
