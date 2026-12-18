"""Small-prompt transfer candidate. Use SMs for misses and avoid a CPU roundtrip."""
from batch.group import library, call, streams
from engine import H, L, K, E, pointers
import torch


def staged(bank,parts,prob,x,mode=0,debug=False,name="device",host_offsets=None):
    assert name=="device" and not debug and host_offsets is None
    d=bank.rank
    work=torch.cuda.current_stream(d)
    if d not in streams:streams[d]=torch.cuda.Stream(device=d)
    transfer=streams[d]
    rows=len(x)
    nnz=rows*K
    h=torch.empty((nnz,H),device=d,dtype=torch.half)
    y=torch.empty((nnz,L),device=d,dtype=torch.float32)
    result=torch.empty((rows,L),device=d,dtype=torch.float32)
    jobs=torch.empty((nnz//16+E+1,3),device=d,dtype=torch.int32)
    lib=library('group75')
    version,slot,slots=bank.staging
    assert version==bank.slot._version
    scratch=bank.prefill_scratch
    transfer.wait_stream(work)
    scratch.record_stream(transfer)
    with torch.cuda.stream(transfer):
        call(lib.fetch_active,pointers([bank.host,bank.payload,bank.scales,slot]),parts[0],scratch)
    desc=pointers([scratch,bank.payload,bank.scales,slot])
    args=(mode,desc,rows,*parts,prob,x,h,y,result,jobs)
    call(lib.run_group,*args,1)
    work.wait_stream(transfer)
    call(lib.run_group,*args,2)
    return result
