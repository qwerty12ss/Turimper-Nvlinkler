"""Measure CUDA substeps separately. Instrument launches, not the inner loops."""
from sweep import *
import subprocess, re, time
home=Path(__file__).parent.resolve()
inc=Path(os.environ['E'])/'mixed75/h/h14/src/qsa'
src=(home/'src/index.cu').read_text().replace('#include "retry14.cu"',(inc/'retry14.cu').read_text())
src=src.replace('extern "C" int pre11','''static cudaEvent_t ticks[9];
extern "C" void assign(int i,cudaEvent_t e){ ticks[i]=e; }
extern "C" int pre11''')
def mark(txt,first,last):
    s=txt.index(first)
    e=txt.index(last,s)
    code=txt[s:e]
    num=1
    def add(match):
        nonlocal num
        out=match.group(0)+f'\n        cudaEventRecord(ticks[{num}],st);'
        num+=1
        return out
    code=re.sub(r'(?:cudaMemsetAsync\(|<<<)[^;]+;',add,code)
    return txt[:s]+'cudaEventRecord(ticks[0],st);\n    '+code+txt[e:]
src=mark(src,'int err=cudaMemsetAsync','}else if(mode==3)')
s=src.index('extern "C" int compact')
src=src[:s]+mark(src[s:],'int err=cudaMemsetAsync','return cudaPeekAtLastError();')
src=mark(src,'order_q<<<(n+31)','return cudaPeekAtLastError();')
(B/'stages.cu').write_text(src)
so=B/'stages.so'
subprocess.run(['nvcc','-arch=sm_75','-std=c++20','-O3','-Xcompiler','-fPIC','--shared','--cudart','shared','-I'+str(inc),'-I'+str(home/'src'),str(B/'stages.cu'),'-o',str(so)],check=True)
refp=load(so,'pre11',7,5)
altp=load(so,'compact',7,4)
ad=load(so,'dense',6,4)
values=[t.cuda.Event(enable_timing=True) for i in range(9)]
assign=ct.CDLL(str(so)).assign
assign.argtypes=[ct.c_int,P];assign.restype=None
for i,x in enumerate(values):
    x.record();assign(i,x.cuda_event)
def bench(step,out):
    width=step*1152
    n=(buf.numel()//width//16)*16
    assert n<=1024
    q=t.randn(n,4,128,device='cuda',dtype=t.float16)
    vis=t.arange(1,n+1,device='cuda',dtype=t.int32)//4+width-1152
    ids=t.empty(n,512,device='cuda',dtype=t.int32)
    z=buf[:n*width].view(n,width)
    compact=width>=49152
    def run(method):
        if compact:
            if method:
                call(altp,q,k,table,vis,z,ids,m,n,width,kb,page)
                return 'reset pack sample threshold filter top512 replay retry_top512'.split()
            call(refp,q,k,table,vis,z,ids,m,n,width,kb,page,2)
            return 'reset sample threshold pack filter top512 replay retry_top512'.split()
        if method:call(ad,q,k,table,vis,z,m,n,width,kb,page)
        else:
            values[0].record();call(pre,q,k,table,vis,z,n,width,kb,page,1,2);values[1].record()
        call(sel,z,vis,ids,n,width,1)
        values[2+method].record()
        return ['pack','dense','select9'] if method else ['dense','select9']
    run(0);ref=ids.clone();run(1);assert t.equal(ref,ids)
    for rep in range(335):
        for method in rng.sample([0,1],2):
            names=run(method)
            values[len(names)].synchronize()
            if rep>=15:
                times=[values[i].elapsed_time(values[i+1])*1000 for i in range(len(names))]
                out.writerows([step,n,rep-15,method,s,us] for s,us in zip(names,times))
    print(step,n,'exact',flush=True)
with open('stages.csv','w') as f,open('power.csv','w') as nv:
    out=csv.writer(f);out.writerow(['step','rows','pair','candidate','op','us'])
    poll=subprocess.Popen(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=timestamp,name,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,utilization.memory,power.draw,power.limit','--format=csv','-lms','200'],stdout=nv)
    try:
        for step in (28,56,113):bench(step,out)
    finally:
        poll.terminate();poll.wait()
