"""VMM-safe TP2 scale exchange. No custom all-reduce or graph registrations."""
from vllm.model_executor.models.dflash2_sm75 import (
    encode_dflash2_mlp_sm75,synchronize_dflash2_mlp_scales,
)
import torch,scale11
_announced=False

def operation(source,bound,limit,mode,rank,ca,nccl=None):
    payload,local=encode_dflash2_mlp_sm75(
        source,down_projection_l2_bound=bound,accumulation_limit=limit)
    if mode=='cag':
        gathered=ca.custom_all_gather(local)
    else:
        assert mode=='ref' and nccl is not None
        gathered=torch.empty(16,dtype=local.dtype,device=local.device)
        nccl.all_gather(gathered,local)
    assert gathered is not None
    h,s=scale11.fused(payload,local,gathered,256,False)
    return h,s,payload,local,gathered

def exchange(source,mlp):
    from vllm.distributed.parallel_state import get_tp_group
    global _announced
    bound,limit=mlp._down_projection_l2_bound,mlp._accumulation_limit
    tp=get_tp_group()
    size=int(mlp.down_proj.tp_size)
    ca=getattr(tp.device_communicator,'ca_comm',None)
    avail=(size==tp.world_size==2 and ca is not None and not ca.disabled
           and source.shape==(8,6144) and source.dtype==torch.float16
           and source.is_cuda and source.is_contiguous()
           and not ca.mnnvl_multicast_ptr)
    if avail:
        avail=ca.should_custom_all_gather(torch.empty(8,dtype=torch.float32,device=source.device))
    if not _announced:
        print('H12Scale16 cag','active' if avail else 'stock',source.device,flush=True)
        _announced=True
    if not avail:
        payload,local=encode_dflash2_mlp_sm75(
            source,down_projection_l2_bound=bound,accumulation_limit=limit)
        return synchronize_dflash2_mlp_scales(payload,local,size)
    return operation(source,bound,limit,'cag',tp.rank_in_group,ca)[:2]
