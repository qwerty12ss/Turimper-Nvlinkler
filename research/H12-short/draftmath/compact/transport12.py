# SPDX-License-Identifier: Apache-2.0
"""Exact K7, 5 layer DFlash2 grouped residual transport experiment. H12T."""
import torch
import triton
import triton.language as tl
from pathlib import Path

@triton.jit
def _round16(v):
    bits = v.to(tl.uint32, bitcast=True)
    return ((bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000).to(tl.float32, bitcast=True)


@triton.jit
def _prep(X, B, D, OUT, BLOCK: tl.constexpr):
    # Input-side grouped convolution. Preserve the FP16 store before /32.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = off // 2048
    c = off % 2048
    g = row * 512 + c // 16
    prev = row > 0
    a = tl.load(X + off).to(tl.float32)
    b = tl.load(X + off - 2048, mask=prev, other=0.0).to(tl.float32)
    u = tl.load(B + c).to(tl.float32) + tl.load(D + g).to(tl.float32)
    v = tl.load(B + 2048 + c, mask=prev, other=0.0).to(tl.float32) + tl.load(D + 128 + g, mask=prev, other=0.0).to(tl.float32)
    h = (u * a + v * b).to(tl.float16)
    tl.store(OUT + off, h.to(tl.float32) * 0.03125)


@triton.jit
def _finish(X, B, D, S, R, W, OUT, NEXT, EPS: tl.constexpr, RESTORE: tl.constexpr, ALIGNED: tl.constexpr, PACKED_IN: tl.constexpr):
    # Keep one CTA per row and 8 warps, matching _sm75_residual_norm.
    row = tl.program_id(0)
    c = tl.arange(0, 2048)
    off = row.to(tl.int64) * 2048 + c
    g = row * 512 + c // 16
    prev = row > 0
    if ALIGNED:
        prv = tl.maximum(row - 1, 0)
        a = tl.load(X + off)
        b = tl.load(X + prv * 2048 + c)
        u = tl.load(B + c).to(tl.float32) + tl.load(D + g).to(tl.float32)
        v = tl.load(B + 2048 + c).to(tl.float32) + tl.load(D + 128 + g).to(tl.float32)
    else:
        a = tl.load(X + off)
        b = tl.load(X + off - 2048, mask=prev, other=0.0)
        u = tl.load(B + c).to(tl.float32) + tl.load(D + g).to(tl.float32)
        v = tl.load(B + 2048 + c, mask=prev, other=0.0).to(tl.float32) + tl.load(D + 128 + g, mask=prev, other=0.0).to(tl.float32)
    if RESTORE:
        s0 = tl.load(S + row).to(tl.float32) * 0.00390625
        if ALIGNED:
            s1 = tl.load(S + tl.maximum(row - 1, 0)).to(tl.float32) * 0.00390625
        else:
            s1 = tl.load(S + row - 1, mask=prev, other=0.0).to(tl.float32) * 0.00390625
        # The down projection and restoration have two distinct FP16 roundings.
        a = (a.to(tl.float32) * s0).to(tl.float16)
        b = (b.to(tl.float32) * s1).to(tl.float16)
    if ALIGNED:
        b = tl.where(prev, b, 0.0)
        v = tl.where(prev, v, 0.0)
    z = u * a.to(tl.float32) + v * b.to(tl.float32)
    if PACKED_IN:
        r = (tl.load(R + off).to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    else:
        r = tl.load(R + off).to(tl.float32)
    state = _round16(z * 256.0 + r)
    upper = (state.to(tl.uint32, bitcast=True) >> 16).to(tl.uint16)
    tl.store(NEXT + off, upper.to(tl.int16, bitcast=True))
    mean_square = tl.sum(state * state, axis=0) / 2048
    inv = tl.rsqrt(mean_square + EPS)
    w = tl.load(W + c).to(tl.float32)
    tl.store(OUT + off, _round16(state * inv * _round16(w)))


def prepare(x,base,delta,variant):
    block,warps=((256,2),(512,4),(256,4),(1024,4))[variant % 4]
    o=torch.empty_like(x)
    _prep[(16384//block,)](x,base,delta,o,block,num_warps=warps)
    return o


def finish(x,base,delta,scales,residual,w,variant):
    o=torch.empty_like(x)
    nr=torch.empty_like(x,dtype=torch.int16)
    _finish[(8,)](x,base,delta,scales if scales is not None else x,residual,w,o,nr,
                 1e-6,scales is not None,variant>=4,residual.dtype==torch.int16,num_warps=8)
    return o,nr


def eligible(layers,norm,x):
    if not (x.is_cuda and x.dtype is torch.float16 and x.shape==(8,2048)
            and x.is_contiguous() and len(layers)==5
            and torch.cuda.get_device_capability(x.device)==(7,5)):
        return False
    for layer in layers:
        if not (layer.use_sm75_transport and layer.mlp._down_projection_l2_bound is not None
                and layer.mlp._accumulation_limit is not None and layer.mlp.down_proj.tp_size==2):
            return False
        for cv in (layer.attention_conv,layer.mlp_conv):
            if not (cv.block_size==8 and cv.taps==2 and cv.group_size==16
                    and cv.num_groups==128 and cv.base_kernel.dtype==x.dtype
                    and cv.base_kernel.shape==(2,2,2048) and cv.base_kernel.is_contiguous()
                    and cv.kernel_projection.weight.shape==(512,2048)
                    and cv.kernel_projection.weight.dtype==x.dtype):
                return False
        for n in (layer.input_layernorm,layer.post_attention_layernorm,norm):
            if not (n.hidden_size==2048 and n.weight.dtype==x.dtype
                    and n.variance_epsilon==1.e-6 and n.weight.is_contiguous()):
                return False
    return True


active=False
def fast(model,positions,x):
    global active
    layers=model.layers
    if not eligible(layers,model.norm,x):
        return None
    from vllm.model_executor.models.dflash2_sm75 import (
        encode_dflash2_mlp_sm75,synchronize_dflash2_mlp_scales)
    variant=int(Path(__file__).with_suffix('.choice').read_text())
    if not active:
        print(f'H12Tc K7 packed grouped residual active variant={variant} device={x.device}',flush=True)
        active=True
    r=x
    x=layers[0].input_layernorm(x)
    for i,layer in enumerate(layers):
        a,b=layer.attention_conv,layer.mlp_conv
        x,d=a.prepare(x)
        x=layer.self_attn(positions=positions,hidden_states=x)
        assert x.shape==(8,2048) and d.stride()==(512,128,1)
        assert x.is_contiguous() and x.dtype==d.dtype==torch.float16
        x,r=finish(x,a.base_kernel[1],d,None,r,layer.post_attention_layernorm.weight,variant)
        d=b.kernel_projection(x).reshape(8,2,2,128)
        assert d.stride()==(512,256,128,1) and d.dtype==x.dtype
        x=prepare(x,b.base_kernel[0],d[:,0],variant)
        mlp=layer.mlp
        gu,_=mlp.gate_up_proj(x)
        h,s=encode_dflash2_mlp_sm75(gu,down_projection_l2_bound=mlp._down_projection_l2_bound,
                                     accumulation_limit=mlp._accumulation_limit)
        h,s=synchronize_dflash2_mlp_scales(h,s,int(mlp.down_proj.tp_size))
        x,_=mlp.down_proj(h)
        assert x.is_contiguous() and x.dtype==torch.float16 and x.shape==(8,2048)
        assert s.dtype==torch.float32 and s.is_contiguous() and s.numel()==8
        n=layers[i+1].input_layernorm if i+1<len(layers) else model.norm
        x,r=finish(x,b.base_kernel[1],d[:,1],s,r,n.weight,variant)
    return x
