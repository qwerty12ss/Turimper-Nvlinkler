"""Compile original and padded FP32 scale paths for SM75 offline."""
import os, triton, torch, scale15
from vllm.model_executor.models.dflash2_sm75 import _sm75_encode_mlp_rows
from triton.backends.compiler import GPUTarget
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
for rank in (-1,0,1):
    fn=_sm75_encode_mlp_rows if rank==-1 else scale15._encode_frame
    const=[3072,32.,32752.,16376.,4096]+([] if rank==-1 else [rank])
    sig=dict(zip(fn.arg_names,['*fp16','*fp16','*fp32','fp32']+['constexpr']*len(const)))
    src=triton.compiler.ASTSource(fn=fn,signature=sig,
        constexprs=dict(zip(fn.arg_names[4:],const)),
        attrs={(n,):[['tt.divisibility',16]] for n in range(3)})
    g=triton.compile(src,target=GPUTarget('cuda',75,32),options={'num_warps':8})
    ptx=g.asm['ptx']
    print(fn.__name__,rank,g.metadata.shared,'smem',ptx.count('st.global'),'stores',
          ptx.count('fma.'),'fma',ptx.count('bar.sync'),'bar',ptx.count('shfl.sync'),'shfl',
          ptx.count('cvt.rn.f16.f32'),'cast16')
