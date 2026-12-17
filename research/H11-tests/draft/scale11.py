from pathlib import Path
import ctypes as C
import torch

lib=C.CDLL(str(Path(__file__).with_name('libscale11.so')))
lib.fused11.argtypes=[C.c_void_p]*5+[C.c_int,C.c_void_p]
counts=None
announced=False
def fused(payload,scales,gathered,threads,audit=False):
    global counts,announced
    if not announced:
        print('H11 fused scale',threads,'audit',audit,flush=True)
        announced=True
    assert payload.numel()==8*3072 and scales.numel()==8 and gathered.numel()==16
    assert payload.is_contiguous() and gathered.is_contiguous() and scales.is_contiguous()
    assert payload.dtype==torch.float16 and scales.dtype==gathered.dtype==torch.float32
    out=torch.empty_like(payload)
    mx=torch.empty_like(scales)
    rc=lib.fused11(payload.data_ptr(),scales.data_ptr(),gathered.data_ptr(),out.data_ptr(),mx.data_ptr(),
                   threads,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('fused11',rc))
    if audit:
        if counts is None: counts=torch.zeros(3,dtype=torch.int64,device=payload.device)
        ref=gathered.view(2,8).amax(dim=0)
        expected=payload*(scales/ref).to(payload.dtype).unsqueeze(-1)
        counts[0].add_(1)
        counts[1].add_(torch.sum(out.view(torch.int16)!=expected.view(torch.int16)))
        counts[2].add_(torch.sum(mx.view(torch.int32)!=ref.view(torch.int32)))
    return out,mx
def reset():
    if counts is not None:counts.zero_()
def report():
    print('H11 scale audit [calls,payload_bitdiff,max_bitdiff]',counts.tolist() if counts is not None else [],flush=True)

