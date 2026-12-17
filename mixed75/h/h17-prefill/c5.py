"""Look for a new crossover, comparing exact top-512, with an explicit ties/retry case."""
from sweep import *
import subprocess
inc=Path(os.environ['E'])/'mixed75/h/h14/src/qsa'
(B/'c5.cu').write_text(Path('src/index.cu').read_text().replace('width<49152','width<18432'))
subprocess.run(['nvcc','-arch=sm_75','-std=c++20','-O3','-Xcompiler','-fPIC','--shared','--cudart','shared','-I'+str(inc),'-I'+str(Path('src').resolve()),str(B/'c5.cu'),'-o',str(B/'c5.so')],check=True)
compact=load(B/'c5.so','compact',7,4)
dense=load(B/'candidate/pp17_index.so','dense',6,4)
def bench(step,kind,w):
    width=step*1152
    n=(buf.numel()//width//16)*16
    assert n*1044<=m.nbytes and n<=1004
    q=t.randn(n,4,128,device='cuda',dtype=t.float16)
    if kind=='ties':q.zero_()
    vis=t.arange(1,n+1,device='cuda',dtype=t.int32)//4+width-1152
    ids=t.empty(n,512,device='cuda',dtype=t.int32)
    z=buf[:n*width].view(n,width)
    def run(method):
        if method:call(compact,q,k,table,vis,z,ids,m,n,width,kb,page)
        else:
            call(dense,q,k,table,vis,z,m,n,width,kb,page)
            call(sel,z,vis,ids,n,width,1)
    run(0);ref=ids.clone();run(1);assert t.equal(ref,ids)
    retry=m.view(t.int32)[3].item()
    times=[[],[]]
    for j in range(24):
        for i in rng.sample([0,1],2):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record();run(i);b.record();b.synchronize()
            if j>=3:times[i].append(a.elapsed_time(b))
    med=list(map(st.median,times))
    w.writerow([step,n,kind,retry,*med,*times[0],*times[1]])
    print(step,kind,retry,*map(lambda x:round(x,4),med),round(100*(1-med[1]/med[0]),2),flush=True)
with open('c5.csv','w') as f:
    w=csv.writer(f);w.writerow(['step','rows','case','retry','dense','compact']+[name+str(i) for name in ('a','b') for i in range(21)])
    for step in range(17,43):bench(step,'normal',w)
    for step in [21,28,35,42]:bench(step,'ties',w)
