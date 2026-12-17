"""Exact DFlash2 row-scale exchange for the 8x3072 SM75 TP2 path only."""
from pathlib import Path
import torch
from vllm.triton_utils import triton, tl
from vllm.model_executor.models.dflash2_sm75 import (
    _bf16_rne, encode_dflash2_mlp_sm75, synchronize_dflash2_mlp_scales,
)
import scale11

# The only changes from _sm75_encode_mlp_rows are the two disjoint scale stores.
# Each power of two is at least 1, so a TP2 sum with +0 preserves every bit.
@triton.jit
def _encode_frame(
    source_ptr,
    payload_ptr,
    scale_ptr,
    down_projection_l2_bound,
    intermediate_width: tl.constexpr,
    activation_gain: tl.constexpr,
    payload_limit: tl.constexpr,
    accumulation_limit: tl.constexpr,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    valid = lane < intermediate_width
    input_base = token * (2 * intermediate_width) + lane

    gate = tl.load(source_ptr + input_base, mask=valid, other=0.0).to(tl.float32)
    value = tl.load(
        source_ptr + input_base + intermediate_width, mask=valid, other=0.0
    ).to(tl.float32)
    gate = _bf16_rne(gate * activation_gain)
    value = _bf16_rne(value * activation_gain)
    gated = _bf16_rne(gate * tl.sigmoid(gate))
    product = _bf16_rne(gated * value)

    largest = tl.max(tl.abs(product), axis=0)
    product_l2 = tl.sqrt(tl.sum(product * product, axis=0))
    required_scale = tl.maximum(
        largest / payload_limit,
        product_l2 * down_projection_l2_bound / accumulation_limit,
    )
    exponent = tl.ceil(tl.log2(tl.maximum(required_scale, 1.0)))
    row_scale = tl.exp2(exponent)
    tl.store(scale_ptr + token + RANK * 8, row_scale)
    tl.store(scale_ptr + token + (1 - RANK) * 8, 0.0)
    tl.store(
        payload_ptr + token * intermediate_width + lane,
        product / row_scale,
        mask=valid,
    )


def frame(source, bound, limit, rank):
    assert (rank in (0,1) and source.shape==(8,6144) and source.dtype==torch.float16
            and source.is_cuda and source.is_contiguous())
    payload = torch.empty((8,3072),device=source.device,dtype=torch.float16)
    pair = torch.empty((16,),device=source.device,dtype=torch.float32)
    _encode_frame[(8,)](source,payload,pair,bound,3072,32.,32752.,limit,4096,rank,num_warps=8)
    return payload, pair


def operation(source, bound, limit, mode, rank, ca, nccl=None):
    if mode=='car':
        payload,pair=frame(source,bound,limit,rank)
        local=pair.narrow(0,rank*8,8)
        gathered=ca.custom_all_reduce(pair)
    else:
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


_mode = None
_announced = False


def exchange(source,mlp):
    from vllm.distributed.parallel_state import get_tp_group
    global _mode,_announced
    if _mode is None:
        _mode=Path(__file__).with_suffix('.choice').read_text().strip()
        assert _mode in ('car','cag')
    bound,limit=mlp._down_projection_l2_bound,mlp._accumulation_limit
    tp=get_tp_group()
    size=int(mlp.down_proj.tp_size)
    ca=getattr(tp.device_communicator,'ca_comm',None)
    avail=(size==tp.world_size==2 and ca is not None and not ca.disabled
           and source.shape==(8,6144) and source.dtype==torch.float16
           and source.is_cuda and source.is_contiguous())
    if avail:
        # Capability check only, no GPU traffic. All AR/AG buffers use standard alignment.
        sample=torch.empty(16 if _mode=='car' else 8,dtype=torch.float32,device=source.device)
        avail=ca.should_custom_ar(sample) if _mode=='car' else ca.should_custom_all_gather(sample)
    if not _announced:
        print('H12Scale15',_mode,'active' if avail else 'stock',source.device,flush=True)
        _announced=True
    if not avail:
        payload,local=encode_dflash2_mlp_sm75(
            source,down_projection_l2_bound=bound,accumulation_limit=limit)
        return synchronize_dflash2_mlp_scales(payload,local,size)
    return operation(source,bound,limit,_mode,tp.rank_in_group,ca)[:2]
