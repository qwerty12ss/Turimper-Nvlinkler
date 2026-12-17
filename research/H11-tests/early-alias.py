from pathlib import Path
import os
eng=Path(os.environ['eng'])
src=Path(os.environ['es'])
assert eng.name.startswith('tp2-H11-tests-')
patch='''.build/site/vllm/model_executor/layers/quantization/fp8.py'''
txt=(src/patch).read_text()
k='        self.moe_kernel.fused_experts.keep_constants(layer)'
assert txt.count(k)==1
txt=txt.replace(k,k+'''
        import temp11
        temp11.stage(layer)''')
compile(txt,patch,'exec')
t=eng/patch
a=t.with_suffix('.h11')
a.write_text(txt)
a.replace(t)
s='''# Staging during Humming weight conversion. Do not scatter 80 temporary scale tensors between pinned weights.
import torch
arena=None
num=0
@torch.no_grad()
def stage(layer):
    global arena,num
    a,b=layer.w13_weight_scale_inv,layer.w2_weight_scale_inv
    assert a.is_cuda and b.is_cuda and a.dtype==b.dtype==torch.float16
    assert a.is_contiguous() and b.is_contiguous()
    assert a.nbytes==4*2**20 and b.nbytes==2*2**20
    if arena is None:
        assert num==0
        arena=torch.empty(240*524288,device=a.device,dtype=a.dtype)
    for off,x in [(0,a),(4,b)]:
        offset=(6*num+off)*524288
        view=arena[offset:offset+x.numel()].view_as(x)
        view.copy_(x)
        x.data=view
    num+=1
    if num==40:
        print('H11 temporary FP8 arena ready',num,flush=True)
        arena=None
'''
(eng/'temp11.py').write_text(s)
