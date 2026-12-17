import os,sys,ctypes as c,time,random,statistics as st,csv
from pathlib import Path
import torch as t
dev=int(sys.argv[1]);t.cuda.set_device(dev)
assert t.cuda.get_device_capability()==(7,5)
f=Path(os.environ['F']);y=Path(os.environ['Y']);z=Path(os.environ['Z'])
P=c.c_void_p
ref=c.CDLL(str(z/'pp17_scan.so')).run;ref.argtypes=[P]*7+[c.c_float,P]
libs=[c.CDLL(str(y/f'c{i}.so')).run for i in [1,2]]
for new in libs:new.argtypes=[P]*7+[c.c_float,c.c_int,P]
st0=t.cuda.current_stream().cuda_stream
t.manual_seed(253+dev);rand=random.Random(243+dev)
q,k=[t.nn.functional.normalize(t.randn((1,4608,8,128),device='cuda'),dim=-1).half() for _ in range(2)]
v=t.randn((1,4608,16,128),device='cuda').half()
g=-.02*t.rand((1,4608,16),device='cuda')
beta=t.rand_like(g);a=t.randn((1,16,128,128),device='cuda')*.15
if dev:g[:,1::3]=-0.;beta[:,::3]=0.;v[:,::19]=-0.;a[:,::2]=-0.
modes=[0,12,14,18,22,24,28]
out={m:t.empty_like(v) for m in modes};state={m:a.clone() for m in modes}
def run(m):
    args=[x.data_ptr() for x in (q,k,v,g,beta,state[m],out[m])]+[128**-.5]
    assert not (libs[m//10-1](*args,m%10,st0) if m else ref(*args,st0))
def eq(u,v):return t.equal(u.view(t.uint8),v.view(t.uint8))
for i in range(9):
    for m in modes:
        run(m);assert eq(out[m],out[0]) and eq(state[m],state[0]),(m,i)
    if i%2:v.normal_();beta.uniform_()
print('bits PASS')
data=[]
for i in range(33):
    for m in rand.sample(modes,len(modes)):
        s=t.cuda.Event(enable_timing=True);e=t.cuda.Event(enable_timing=True)
        s.record()
        for j in range(5):run(m)
        e.record()
        if i>=4:data.append((i,m,s,e))
t.cuda.synchronize()
stats={m:[] for m in modes}
with open(f/'data'/f'pack23-{dev}.csv','w') as fo:
    w=csv.writer(fo,lineterminator='\n');w.writerow(['i','method','us'])
    for i,m,s,e in data:
        val=s.elapsed_time(e)*200;stats[m].append(val);w.writerow([i,m,val])
for m in modes:
    assert eq(state[m],state[0]) and eq(out[m],out[0])
    print(m,round(st.median(stats[m]),1),round(100*(1-st.median(x/y for x,y in zip(stats[m],stats[0]))),2))
