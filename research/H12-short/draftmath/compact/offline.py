"""Offline SM75 compile for arithmetic and register inspection. No device."""
import triton,torch,transport12,sys
sys.path.append('..')
import benchtransport as bt,bench
from triton.backends.compiler import GPUTarget
from pathlib import Path
import tempfile,re,os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
def compilek(f,types,values,warps=8):
    names=f.arg_names
    types=types.split()
    assert len(types)+len(values)==len(names)
    sig=dict(zip(names,types+['constexpr']*len(values)))
    c=dict(zip(names[len(types):],values))
    a={(i,):[['tt.divisibility',16]] for i,arg in enumerate(types)}
    src=triton.compiler.ASTSource(fn=f,signature=sig,constexprs=c,attrs=a)
    g=triton.compile(src,target=GPUTarget('cuda',75,32),options={'num_warps':warps})
    ptx=g.asm['ptx']
    print(f.__name__,g.metadata.shared,'smem',ptx.count('fma.'),'fma',ptx.count('bar.sync'),'bar',ptx.count('shfl.sync'),'shfl',ptx.count('cvt.rn.f16.f32'),'cast16')
    return ptx,g.asm['ttgir']
with tempfile.TemporaryDirectory(dir=bt.D) as tmp:
    ref=bench.module(Path(tmp),bt.source())
    refptx,ttg=compilek(ref._sm75_residual_norm,'*fp16 *fp32 *fp32 *fp32 *fp16',[2048,1.e-6,256.,True,2048])
    print([l.strip().split('loc(')[0] for l in ttg.splitlines() if 'mean_square = ' in l or 'convert_layout' in l])
    conv,_=compilek(ref._dflash2_grouped_conv_kernel,'*fp16 *fp16 *fp16 *fp32',[2048,512,128,2048,2048,2048,8,16,2,512],4)
    for v in [0,1]:
        for m in [0,1]:
            for r in ['*fp16','*i16']:
                ptx,ttg=compilek(transport12._finish,'*fp16 *fp16 *fp16 *fp32 '+r+' *fp16 *fp16 *i16',[1.e-6,bool(m),bool(v),r=='*i16'])
                print([l.strip().split('loc(')[0] for l in ttg.splitlines() if 'mean_square = ' in l or 'convert_layout' in l])
    compilek(transport12._prep,'*fp16 *fp16 *fp16 *fp16',[256],2)
