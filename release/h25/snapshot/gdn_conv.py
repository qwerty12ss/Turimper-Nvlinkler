# Modified for the single-request SM75 FP8 TP2 benchmark. See SOURCES.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def conv_elem(history,weight,cols,t0,t1,t2,node):
    acc=tl.full(cols.shape,0.,tl.float32)
    acc+=tl.load(history+t0*4096+cols)*tl.load(weight+cols*4)
    acc+=tl.load(history+t1*4096+cols)*tl.load(weight+cols*4+1)
    acc+=tl.load(history+t2*4096+cols)*tl.load(weight+cols*4+2)
    acc+=tl.load(history+(3+node)*4096+cols)*tl.load(weight+cols*4+3)
    return (acc/(1+tl.exp(-acc))).to(tl.float16).to(tl.float32)

@triton.jit
def hist_update(state,x,hist,tokens,indices,SR:tl.constexpr,SC:tl.constexpr,ST:tl.constexpr,SX:tl.constexpr,offsets=None):
    r=tl.program_id(0)*128+tl.arange(0,128)
    idx=tl.load(indices)
    previous=tl.load(tokens)
    if (idx<=0)|(previous<1)|(previous>8):
        if offsets is not None:
            if tl.program_id(0)==0:
                tl.store(offsets+r,-1,mask=r<8)
        return
    if offsets is not None:
        if tl.program_id(0)==0:
            tl.store(offsets+r,idx.to(tl.int64)*SR+(r+2)*ST,mask=r<8)
    row=idx.to(tl.int64)*SR+r*SC
    offset=(previous-1)*ST
    a=tl.load(state+row+offset)
    b=tl.load(state+row+offset+ST)
    c=tl.load(state+row+offset+2*ST)
    tl.debug_barrier()
    tl.store(hist+r,a)
    tl.store(hist+4096+r,b)
    tl.store(hist+8192+r,c)
    tl.store(state+row,b)
    tl.store(state+row+ST,c)
    for i in tl.static_range(8):
        v=tl.load(x+SX*i+r)
        tl.store(state+row+(2+i)*ST,v)
        tl.store(hist+(3+i)*4096+r,v)

def update_history(state,x,hist,tokens,indices):
    import wide
    offsets=state.new_empty((8,),dtype=torch.long)
    wide.register("history",state,offsets,state.shape[1],state.stride(1))
    import nv20
    if nv20.enabled() and not nv20.os.getenv('NV20_NO_K4'):
        nv20.save(state,x,hist,tokens,indices,offsets)
    else:
        hist_update[(32,)](state,x,hist,tokens,indices,*state.stride(),x.stride(0),offsets)


@triton.jit
def prepare_terms(history, weight, tree, A, bias, a, b, indices, prev, terms, offsets,
                  SR:tl.constexpr, SA:tl.constexpr, SB:tl.constexpr, scale):
    # 256 independent 128-channel convolutions and one CTA for all gates.
    block=tl.program_id(0)
    j=tl.arange(0,128)
    if block==256:
        x=tl.load(a+(j//16)*SA+j%16).to(tl.float32)+tl.load(bias+j%16).to(tl.float32)
        soft=tl.where(x<=20.,tl.log(1.+tl.exp(x)),x)
        g=-tl.exp(tl.load(A+j%16).to(tl.float32))*soft
        y=tl.load(b+(j//16)*SB+j%16).to(tl.float32)
        tl.store(terms+j*260+256,tl.exp(g))
        tl.store(terms+j*260+257,tl.sigmoid(y))
        prior=tl.load(prev).to(tl.int32)-1
        i=tl.where(j==8,prior,j)
        ids=tl.load(indices+i,mask=(i>=0)&(i<8),other=0).to(tl.int64)
        tl.store(offsets+j,tl.where(tl.load(indices)>0,ids*SR,0),mask=j<9)
    else:
        t=block//32
        tile=block%32
        row=tree+t*16
        t0=tl.load(row+10)
        t1=tl.load(row+11)
        t2=tl.load(row+12)
        val=conv_elem(history,weight,tile*128+j,t0,t1,t2,t)
        if tile<16:
            val=val*tl.rsqrt(tl.sum(val*val)+1e-6)
            if tile<8:
                val=val*scale
            # One K/Q pair shared by two adjacent V heads.
            slot=(tile%8)*2+tl.where(tile<8,1,0)
            tl.store(terms+(t*16+slot)*260+j,val)
        else:
            tl.store(terms+(t*16+tile-16)*260+128+j,val)

rows,threads=2,256

def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    history, weight,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
):
    """K7 / single-request tree path only. Other shapes use vLLM upstream."""
    import wide
    assert q.shape==k.shape==(1,8,8,128) and v.shape==(1,8,16,128)
    assert q.dtype==history.dtype==torch.float16 and history.is_contiguous()
    assert history.numel()==11*4096 and weight.is_contiguous() and weight.numel()==4096*4
    assert a.shape==b.shape==(8,16) and a.stride(1)==b.stride(1)==1
    assert dt_bias.is_contiguous() and A_log.is_contiguous() and dt_bias.numel()==A_log.numel()==16
    assert use_qk_l2norm_in_kernel and inplace_final_state and not is_kda
    assert beta==1.0 and threshold==20. and wide.active(8)
    assert ssm_state_indices.shape[0]==1 and ssm_state_indices.numel()>=8 and ssm_state_indices.stride(-1)==1
    assert num_accepted_tokens.numel()>=1 and initial_state.stride(0)%4==0
    assert initial_state.data_ptr()%16==0 and initial_state.stride(0)>=262144
    terms=wide.recurrent(initial_state,ssm_state_indices)
    out=q.new_empty(v.shape)
    import nv20
    if nv20.history is not None:
        nv20.launch(history,weight,wide.prepared_tree,A_log,dt_bias,a,b,ssm_state_indices,num_accepted_tokens,
                    terms,initial_state.stride(0),128**-0.5 if scale is None else scale)
    else:
        prepare_terms[(257,)](history,weight,wide.prepared_tree,A_log,dt_bias,a,b,
        ssm_state_indices,num_accepted_tokens,terms,terms[-18:].view(torch.int64),
        initial_state.stride(0),a.stride(0),b.stride(0),128**-0.5 if scale is None else scale,
        num_warps=4,num_stages=1)
    import window18
    opt=window18.arm in ('b','s','U','V') and torch.cuda.is_current_stream_capturing() and (rows,threads)==(2,256)
    if opt:window18.count["gdn19"]+=1
    wide.check((wide.delta19 if opt else wide.deltalib).verify_rows(initial_state.data_ptr(),wide.prepared_tree.data_ptr(),
                  terms.data_ptr(),out.data_ptr(),3 if opt else rows,threads,wide.stream()))
    return out,initial_state

@triton.jit
def prepare(src,dst):
    row=tl.arange(0,8)*16
    depth=tl.load(src+row+9)
    tl.store(dst+row+8,tl.load(src+row+8))
    tl.store(dst+row+10,tl.where(depth<3,depth,3+tl.load(src+row+tl.maximum(0,depth-3))))
    tl.store(dst+row+11,tl.where(depth<2,depth+1,3+tl.load(src+row+tl.maximum(0,depth-2))))
    tl.store(dst+row+12,tl.where(depth<1,2,3+tl.load(src+row+tl.maximum(0,depth-1))))
