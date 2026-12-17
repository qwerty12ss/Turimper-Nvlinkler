# SPDX-License-Identifier: Apache-2.0
# Based on vLLM qwen4_exp/nvidia/ops/hc.py, contributors to the vLLM project.
from vllm.triton_utils import triton,tl
import torch
@triton.jit
def both_kernel(x,g,here,there,sx,sg,B:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    col=tl.program_id(1)*B+tl.arange(0,B)
    acc=tl.zeros([B],tl.float32)
    for i in tl.static_range(4):
        b=tl.load(g+row*sg+i*2048+col)
        a=tl.load(x+row*sx+i*2048+col)
        acc+=tl.sigmoid(b.to(tl.float32))*a.to(tl.float32)
    acc/=4
    tl.store(there+row*2048+col,acc)
    tl.store(here+row*2048+col,acc)
def both(x,g,here,there):
    both_kernel[(2304,4)](x,g,here,there,x.stride(0),g.stride(0),512)
@triton.jit
def add_kernel(x,y,o,B:tl.constexpr):
    off=tl.program_id(0)*B+tl.arange(0,B)
    a=tl.load(x+off)
    b=tl.load(y+off)
    v=a+b
    tl.store(o+off,tl.where(v==0,0.,v))
def add(x,y):
    o=torch.empty_like(x)
    add_kernel[(4608,)](x,y,o,1024)
    return o
def make_sum(path):
    import ctypes as c
    fn=c.CDLL(str(path)).sum2
    fn.argtypes=[c.c_void_p]*4
    def add2(x,y):
        o=torch.empty_like(x)
        rc=fn(x.data_ptr(),y.data_ptr(),o.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return o
    return add2
def attach(cfg,rank):
    import pp20,hc14
    from vllm.models.qwen4_exp.nvidia import model as M
    from torch.distributed import _symmetric_memory as sym
    orig=M._prefill_hc_reduce_scatter
    gate=hc14.direct
    checking=bool(cfg.get('shadow20',False))
    from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod
    linear=RowParallelLinear.forward
    cnt=[0,0,0,0]
    pending=None
    bad=[[],[],[],[]]
    baseadd=pp20.jadd
    if cfg['pp20']&8:
        if not hasattr(pp20,'scatter'):
            group=M.get_tp_group().device_group
            dtype=torch.float16
            shape=(2,2304,2048)
            buf=sym.empty(shape,dtype=dtype,device=torch.device('cuda',torch.cuda.current_device()))
            handle=sym.rendezvous(buf,group)
            assert handle.world_size==2 and handle.rank==rank
            peer=handle.get_buffer(rank^1,shape,dtype)
            pp20.scatter=(handle,buf,peer,make_sum(pp20.ROOT/'half20.so'))
        hd,buf,peer,fn=pp20.scatter
        if cfg["pp20"]&64:
            if not hasattr(pp20,'dma'):pp20.dma=torch.cuda.Stream()
            dma=pp20.dma
            def project(layer,input_):
                nonlocal pending
                x=input_
                if (x.shape!=(4608,2048) or x.dtype!=torch.float16 or not x.is_contiguous()
                    or not layer.input_is_parallel or layer.reduce_results or layer.bias is not None
                    or not layer.return_bias or not isinstance(layer.quant_method,UnquantizedLinearMethod)
                    or not layer.prefix.endswith(('.linear_attn.out_proj','.self_attn.o_proj'))
                    or layer.weight.shape!=(2048,2048) or layer.weight.dtype!=torch.float16
                    or not layer.weight.is_contiguous() or torch.cuda.is_current_stream_capturing()):
                    return linear(layer,x)
                assert pending is None
                if not cnt[0]:hd.barrier()
                z=torch.empty_like(x);w=layer.weight.T
                first,second=(slice(0,2560),slice(2560,4608)) if rank else (slice(2048,4608),slice(0,2048))
                torch.mm(x[first],w,out=z[first])
                main=torch.cuda.current_stream()
                dma.wait_stream(main)
                with torch.cuda.stream(dma):
                    peer[cnt[0]&1].copy_(z.view(2,2304,2048)[rank^1],non_blocking=True)
                torch.mm(x[second],w,out=z[second])
                main.wait_stream(dma)
                cnt[2]+=1
                pending=z
                if checking:
                    pending=linear(layer,x)[0]
                    bad[2].append((pending.view(torch.int16)!=z.view(torch.int16)).any())
                return pending,None
            RowParallelLinear.forward=project
        if cfg["pp20"]&128:
            import ctypes as c
            send=c.CDLL(str(pp20.ROOT/'mirror.so')).sendadd
            send.argtypes=[c.c_void_p]*4+[c.c_int,c.c_void_p]
            def jadd(a,b):
                nonlocal pending
                if (a.shape!=(4608,2048) or b.shape!=a.shape or a.dtype!=torch.float16 or b.dtype!=a.dtype
                    or not (a.is_contiguous() and b.is_contiguous()) or (a.data_ptr()|b.data_ptr())%16
                    or torch.cuda.is_current_stream_capturing()):return a+b
                assert pending is None
                if not cnt[0]:hd.barrier()
                z=torch.empty_like(a)
                rc=send(a.data_ptr(),b.data_ptr(),z.data_ptr(),peer[cnt[0]&1].data_ptr(),rank^1,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
                cnt[3]+=1;pending=z
                if checking:
                    pending=a+b
                    bad[3].append((pending.view(torch.int16)!=z.view(torch.int16)).any())
                return pending
            pp20.jadd=jadd
        def scatter(x):
            nonlocal pending
            if x.shape!=(4608,2048) or x.dtype!=torch.float16 or not x.is_contiguous() or torch.cuda.is_current_stream_capturing():return orig(x)
            idx=cnt[0]&1
            parts=x.view(2,2304,2048)
            if pending is None:
                if not cnt[0]:hd.barrier()
                peer[idx].copy_(parts[rank^1],non_blocking=True)
            else:
                assert x.data_ptr()==pending.data_ptr()
                pending=None
            hd.barrier()
            out=fn(parts[0],buf[idx]) if rank==0 else fn(buf[idx],parts[1])
            cnt[0]+=1
            if checking:
                ref=orig(x)
                bad[0].append((ref.view(torch.int16)!=out.view(torch.int16)).any())
                return ref
            return out
        M._prefill_hc_reduce_scatter=scatter
    if cfg['pp20']&16:
        def direct(x,g,n):
            if checking:ref=gate(x,g,n).clone()
            hc14.handle.barrier()
            both(x,g,hc14.local,hc14.remote)
            hc14.handle.barrier()
            cnt[1]+=1
            if checking:
                bad[1].append((hc14.dst.view(torch.int16)!=ref.view(torch.int16)).any())
                hc14.dst.copy_(ref)
            return hc14.dst
        hc14.direct=direct
    def close():
        M._prefill_hc_reduce_scatter=orig
        pp20.jadd=baseadd
        RowParallelLinear.forward=linear
        assert pending is None
        hc14.direct=gate
        if pp20.track:print('PP20 F',rank,cnt,[int(torch.stack(x).sum()) if x else 0 for x in bad],flush=True)
    return close
