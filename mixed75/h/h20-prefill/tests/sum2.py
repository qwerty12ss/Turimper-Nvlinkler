import os,sys,torch as t,statistics as st,csv
sys.path.insert(0,os.environ['F']+'/src')
dev=int(sys.argv[1]);t.cuda.set_device(dev)
import hc20 as h
from vllm.models.qwen4_exp.nvidia.ops import hc
t.manual_seed(2000+dev)
add2=h.make_sum(os.environ["Y"]+"/half20.so")
def delta(u,v):return int((u.view(t.int16)!=v.view(t.int16)).sum())
with open(os.environ['F']+f'/data/sum2-{dev}.csv','w') as f:
 out=csv.writer(f,lineterminator='\n');out.writerow(['test','operation','rep','us','changed'])
 for test in range(3):
    s=t.randn(2,2304,2048,dtype=t.float16,device='cuda')
    a,b=s
    if test==1:s[:,::2,:]=-0.;s[:,1::2,:]=0.
    if test==2:
        x=t.arange(65536,device='cuda',dtype=t.int32).short().view(t.float16)
        x[~t.isfinite(x)]=0
        a.copy_(x.repeat(72).view_as(a));b.copy_(a.flip(1))
    v=s.sum(dim=0)
    x,g=t.randn((2,2304,8192),dtype=t.float16,device='cuda')
    gate=hc.hc_gate_mix(x,g,4)
    here,there=t.empty_like(gate),t.empty_like(gate)
    def base():
        for i in (0,1152):
            hc._hc_gate_mix_kernel[(1152,4)](x[i:],g[i:],here[i:],8192,8192,2048,8192,4,512,launch_pdl=False)
            there[i:i+1152].copy_(here[i:i+1152])
        return here
    def both():h.both(x,g,here,there);return here
    for name,run in [('sum',lambda:s.sum(0)),('plus',lambda:a+b),('zero',lambda:h.add(a,b)),('sum2',lambda:add2(a,b))]:
        def check(z):
            return delta(z,gate)+delta(there,gate) if name in ('stripe','both') else delta(v,z)
        val=check(run());samples=[]
        for i in range(35):
            A=t.cuda.Event(enable_timing=True);B=t.cuda.Event(enable_timing=True)
            A.record();z=run();B.record();B.synchronize()
            if i>=4:
                us=1000*A.elapsed_time(B);samples.append(us);out.writerow([test,name,i-4,us,val])
        print(test,name,'us',round(st.median(samples),2),'diff',val,flush=True)
        assert name=='plus' or (not val and not check(z))
