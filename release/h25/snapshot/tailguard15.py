"""One partial prefill, no new KV positions. SM75 H14 TP2 only."""
import os
import torch
import prefill75, qsa10, select9, spare75
from vllm.distributed.parallel_state import get_tp_group
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as op

def split(rows,rank):
    m = ((rows+31)//32)*16
    return (0,m) if rank==0 else (rows-m,rows)

def run(original,shadow,counts,q,k,t,loc,v,topk,ratio,longest,out,length,*,tune_sm75=False):
    import k7_routes
    def old():
        return original(q,k,t,loc,v,topk,ratio,longest,out,length,tune_sm75=tune_sm75)
    n=len(q)
    # This function is installed for the specific, serial prefill request only.
    # A local rejection (e.g. failed calibration) must never split TP ranks
    # between the original and the new collective sequences.
    group=get_tp_group()
    if group.world_size!=2 or torch.cuda.is_current_stream_capturing():
        return old()
    eligible = not (not tune_sm75 or not 1024<=n<2304 or topk!=2048 or ratio!=4
        or not getattr(k7_routes.pool,'_quick14',False) or not k7_routes.pool.hot.live
        or torch.cuda.is_current_stream_capturing() or os.getenv('HYBRID_SORT')
        or prefill75.barred or prefill75.mode!=1 or prefill75.order!=2
        or qsa10._h11_width!=49152 or qsa10.MODE or loc.numel()!=2
        or q.shape[1:]!=(4,128) or k.shape[1:]!=(576,1,128) or t.shape[0]!=1
        or q.dtype!=torch.float16 or k.dtype!=q.dtype or q.device!=k.device
        or k.stride(0)%8 or k.stride(1)!=128 or k.stride(-1)!=1
        or t.stride(-1)!=1 or t.dtype!=torch.int32 or v.dtype!=t.dtype
        or out.dtype!=v.dtype or v.numel()!=n or out.shape!=(n,512)
        or not all(a.is_contiguous() for a in (q,v,out))
        or (q.data_ptr()|k.data_ptr())%32)
    width=min(((length+255)//256)*64,t.shape[1]*576)
    eligible = eligible and 16384<=width<=137216 and torch.cuda.get_device_capability(q.device)==(7,5)
    scratch=spare75.index(64<<20,op._TOPK_WORKSPACE_BYTES) if eligible else None
    vote=torch.tensor([int(scratch is not None), n, width],device='cpu',dtype=torch.int32)
    both=[torch.empty_like(vote) for _ in range(2)]
    torch.distributed.all_gather(both,vote,group=group.cpu_group)
    if scratch is None or not torch.equal(both[0],both[1]):
        return old()
    if shadow:
        old()
    buf,meta=scratch
    chunk=(buf.numel()//width//16)*16
    a,b=split(n,group.rank_in_group)
    local=out.new_empty((b-a,512)) if shadow else out[a:b]
    for i in range(a,b,chunk):
        j=min(b,i+chunk)
        scores=buf[:(j-i)*width].view(j-i,width)
        dst=local[i-a:j-a]
        if not qsa10.try_prefill(q[i:j],k,t,v[i:j],scores,dst,meta,2):
            prefill75.apply(q[i:j],k,t,v[i:j],scores,2)
            select9.choose(scores,v[i:j],dst)
    both=group.all_gather(local,dim=0)
    m=b-a
    if shadow:
        counts[1]+=int((out[:m]!=both[:m]).count_nonzero().item())
        counts[1]+=int((out[-m:]!=both[m:]).count_nonzero().item())
    else:
        out[:m].copy_(both[:m])
        out[m:].copy_(both[-(n-m):])
    counts[0]+=1
    counts[2]+=m*512
    counts[3]=width

def install(shadow):
    old=op.qsa_select_paged_prefill
    counts=[0,0,0,0]
    def invoke(*args,**kwargs):
        return run(old,shadow,counts,*args,**kwargs)
    op.qsa_select_paged_prefill=invoke
    def close():
        op.qsa_select_paged_prefill=old
        print("H15 tail",int(shadow),*counts,"order",prefill75.order,flush=True)
    return close
