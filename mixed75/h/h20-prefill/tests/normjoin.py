"""Generate the test from the installed Apache-2.0 vLLM HC kernel, retaining its reduction order."""
import os,sys,inspect,importlib.util,csv,statistics as st,ctypes as c
from pathlib import Path
import torch as t
dev=int(sys.argv[1])
t.cuda.set_device(dev)
from vllm.models.qwen4_exp.nvidia.ops import hc
sys.path.insert(0,os.environ['F']+'/src')
import hc20
t.manual_seed(71000+dev)
build=Path(os.environ['Y'])
s=inspect.getsource(hc._hc_combine_norm_kernel.fn)
s=s[s.index('def _hc_combine_norm_kernel'):]
s=s.replace('    block_ptr,','    block_ptr,\n    other_ptr,',1)
p=s.index('    block = tl.load(')
q=s.index('    if inj_ptr is not None:',p)
s=s[:q]+s[p:q].replace('block =','other =').replace('block_ptr','other_ptr')+'''    block = (block + other).to(tl.float16)
    block = tl.where(block == 0., 0., block).to(tl.float16)
'''+s[q:]
src=build/f'hcn{dev}.py'
src.write_text('# SPDX-License-Identifier: Apache-2.0\n# Copyright contributors to the vLLM project\nfrom vllm.triton_utils import triton,tl\n@triton.jit\n'+s)
spec=importlib.util.spec_from_file_location('hcn'+str(dev),src)
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
spec.loader.exec_module(mod)
base=hc._hc_combine_norm_kernel[(9216,)]
both=mod._hc_combine_norm_kernel[(9216,)]
sum2=hc20.make_sum(build/'half20.so')
def fresh(n):return t.randn((2304,n),device='cuda',dtype=t.float16)
def event():return t.cuda.Event(enable_timing=True)
def delta(z,r):return int((z.view(t.int16)!=r.view(t.int16)).sum())
with open(Path(os.environ['F'])/f'data/normjoin-{dev}.csv','w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['weight','injection','size','rep','baseline_us','joined_us','delta_us','changed_residual','changed_norm','regs','shared','spills'])
    for dt in [t.float16,t.float32]:
        for wi,withinj in [(8192,True),(2048,True),(8192,False)]:
            x,y=fresh(2048),fresh(2048);res=fresh(8192)
            x[:16].fill_(-0.);y[:16].fill_(-0.);res[:16].fill_(-0.)
            w=t.randn((wi,),device='cuda',dtype=dt)
            inj=fresh(4) if withinj else None
            a,b,u,v=[t.empty_like(res) for _ in range(4)]
            args=[2048,8192,4 if withinj else 0,8192,8192,2048,4,wi==2048,1.e-6,512,False]
            def trial(j):
                if j:return both(x,y,res,inj,w,u,v,*args)
                return base(sum2(x,y),res,inj,w,a,b,*args)
            ref=hc.hc_combine_norm(res,sum2(x,y),inj,w,1.e-6,4)
            before=trial(0);after=trial(1)
            assert not delta(ref[0],a) and not delta(ref[1],b)
            stats=(after.n_regs,after.metadata.shared,after.n_spills)
            vals=[]
            for rep in range(23):
                times={}
                for j in (rep&1,1-(rep&1)):
                    A=event();B=event()
                    A.record()
                    for _ in range(12):trial(j)
                    B.record();B.synchronize()
                    times[j]=A.elapsed_time(B)*1000/12
                if rep<4:continue
                gap=times[0]-times[1]
                vals.append(gap)
                out.writerow([str(dt),withinj,wi,rep,times[0],times[1],gap,delta(a,u),delta(b,v),*stats])
            print(dt,wi,withinj,'base regs',before.n_regs,'joined regs/shmem/spills',stats,'changed',delta(a,u),delta(b,v),'gain us',round(st.median(vals),3),flush=True)
