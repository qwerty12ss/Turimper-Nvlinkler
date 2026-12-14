from types import SimpleNamespace
import torch,numpy as np,json
from pathlib import Path
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_nvfp4_moe_layer_for_marlin
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe,scalar_types
def prepare(buf,r):
    n=len(buf)
    c=torch.from_numpy(np.ascontiguousarray(buf)).cuda()
    G=c[:,:,-4:].contiguous().view(torch.float32).reshape(n,3)
    assert torch.equal(G[:,0],G[:,1])
    S=c[:,:,524288:-4]
    W=c[:,:,:524288]
    def tp(buf,k):
        a=buf[:,:2].reshape(n,2,2,256,2048//k)[:,:,r].reshape(n,512,2048//k)
        b=buf[:,2].reshape(n,2048,2,256//k)[:,:,r]
        return a.contiguous(),b.contiguous()
    w1,w2=tp(W,2)
    s1,s2=tp(S,16)
    layer=SimpleNamespace(num_experts=n,hidden_size=2048,intermediate_size_per_partition=256,params_dtype=torch.float16)
    return prepare_nvfp4_moe_layer_for_marlin(layer,w1,s1.view(torch.float8_e4m3fn),G[:,0].contiguous(),w2,s2.view(torch.float8_e4m3fn),G[:,2].contiguous(),True)
def invoke(weights,x,ids,prob,emap,**kwargs):
    a,b,c,d,e,f=weights
    return fused_marlin_moe(x,a,d,None,None,b,e,prob.float(),ids,scalar_types.float4_e2m1f.id,global_num_experts=256,expert_map=emap,global_scale1=c,global_scale2=f,**kwargs)
