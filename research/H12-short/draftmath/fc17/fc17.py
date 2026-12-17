"""Conditional exact TP2 FC. Uses only vLLM custom_all_gather on pre-registered IPC buffers."""
from pathlib import Path
import ctypes as C,torch,fc16
D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(D/'libfc17.so'))
check=lib.check17
check.argtypes=[P,P,I,P];check.restype=I
merge=lib.merge17
merge.argtypes=[P]*5+[I,I,P];merge.restype=I

def apply(mode,x,w,rank,ca,side):
    assert x.shape==(8,10240) and w.shape==(2048,8320)
    assert x.is_contiguous() and w.is_contiguous() and rank in (0,1)
    main=torch.cuda.current_stream()
    assert side.cuda_stream!=main.cuda_stream
    overlap=not (mode&8)
    staged=int(bool(mode&2))
    tile=mode&1
    variant=6 if mode&4 else 4
    flags=torch.empty(32,dtype=torch.int32,device=x.device)
    # The first gather and the second always run in the same order on both
    # ranks. No conditional path performs communication.
    if overlap:side.wait_stream(main)
    with torch.cuda.stream(side if overlap else main):
        pair=ca.custom_all_gather(x)
        assert pair is not None
        rc=check(pair.data_ptr(),flags.data_ptr(),tile,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('FC17 compare',rc))
    local=fc16.local(x,w,rank,variant)
    if overlap:main.wait_stream(side)
    joined=ca.custom_all_gather(local)
    assert joined is not None
    if staged:
        y=joined.view(2,8,1024).transpose(0,1).contiguous().view(8,2048)
    else:y=x.new_empty((8,2048))
    rc=merge(x.data_ptr(),w.data_ptr()+(1-rank)*(w.nbytes//2),joined.data_ptr(),
             flags.data_ptr(),y.data_ptr(),rank,staged,main.cuda_stream)
    if rc:raise RuntimeError(('FC17 merge',rc))
    return y,flags
