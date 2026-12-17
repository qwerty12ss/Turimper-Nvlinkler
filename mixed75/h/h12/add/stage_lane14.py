"""Post-load selection for measured SM75 DFlash2 P13 geometries."""
import torch,json
from pathlib import Path
import p13,lane14

seen=set()
def wrap(label,mode,n,k,old):
    divide=label=='o'
    def run(layer,x,w,bias):
        if (x.shape==(8,k) and x.dtype==torch.float16 and x.is_contiguous()
                and w.shape==(n,k*13//16) and w.is_contiguous() and bias is None):
            if label not in seen:
                print('H12 lane14 active',label,mode,x.device,flush=True)
                seen.add(label)
            return lane14.launch(mode,x,w,divide)
        if label=='qkv':
            from stage13 import decompress
            return old(layer,x,decompress(w),bias)
        return old(layer,x/256. if divide else x,w,bias)
    return run
def setup(model,variants):
    options=json.loads(Path(__file__).with_name('lane14.choice').read_text())
    saved=0
    assert len(model.layers)==5 and torch.cuda.get_device_capability()==(7,5)
    for i,layer in enumerate(model.layers):
        dims=[('qkv',layer.self_attn.qkv_proj,1280,2048),('o',layer.self_attn.o_proj,2048,1024),
              ('gate_up',layer.mlp.gate_up_proj,6144,2048),('down',layer.mlp.down_proj,2048,3072)]
        if i==0:dims.append(('fc',model.fc,2048,10240))
        for label,mod,n,k in dims:
            if label not in options:continue
            old=mod.quant_method._gemm_impl
            assert mod.weight.is_contiguous() and mod.weight.dtype==torch.float16 and mod.bias is None
            if label=='qkv':
                assert mod.weight.shape==(n,k) and old.__name__=='cuda_unquantized_gemm'
                assert not getattr(mod,'use_skinny_gemm',False)
                # The context path has already made its own dense K/V buffer.
                assert model._fused_kv_weight.shape==(1280,2048) and model._fused_kv_bias is None
                packed=p13.pack(mod.weight)
                saved+=mod.weight.nbytes-packed.nbytes
                mod.weight.data=packed
            else:
                assert label in variants and mod.weight.shape==(n,k*13//16)
            if label=='o':
                assert layer.self_attn.output_input_scale==256.0
                layer.self_attn.output_input_scale=1.
            mod.quant_method._gemm_impl=wrap(label,options[label],n,k,old)
    print('H12 lane14 initialized',options,'extra saved bytes',saved,flush=True)
    return saved
