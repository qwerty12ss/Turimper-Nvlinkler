"""Short paired CUDA Graph experiment, invoked by the parent gate only."""
import os,sys,ctypes as C, csv,json,hashlib,time,statistics as st,subprocess
from pathlib import Path
assert Path.cwd().name.startswith(('tp2-H11-','tp2-H12-'))
uuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(uuids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==uuids
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['t']='/dev/shm/h11-k7.2RM4U9'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE.parent))
import torch
import numpy as np
from screen import ROOT,PERF,Task,fit
torch.set_num_threads(1)
assert torch.cuda.device_count()==2 and all('2080 Ti' in torch.cuda.get_device_name(i) for i in [0,1])
torch.set_grad_enabled(False)
P=C.c_void_p
def library(path,has13,test):
    lib=C.CDLL(str(path))
    lib.config10.argtypes=[C.c_int,C.c_int,P]
    lib.config12.argtypes=[C.c_int]
    if has13:lib.config13.argtypes=[C.c_int]
    if test:
        lib.snapshot13.argtypes=[P]
        assert lib.bytes13()==393252
    lib.reset_policy.argtypes=[P]
    lib.propose_tree.argtypes=[P]*6
    lib.walk_tree.argtypes=[P]*8
    return lib
def save(f,rows):
    with open(HERE/f,'w') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
ref=library(ROOT/'tree12.so',False,False)
candidate=library(HERE/'tree13.so',True,False)
test=library(HERE/'test13.so',True,True)
def boot(lib,arm,mode,s):
    assert lib.config10(3,0,fit.ctypes.data)==0
    assert lib.config12(arm)==0
    if lib!=ref:assert lib.config13(mode)==0
    assert lib.reset_policy(s)==0
def snapshot(lib):
    torch.cuda.current_stream().synchronize()
    x=np.empty(lib.bytes13(),dtype=np.uint8)
    assert lib.snapshot13(x.ctypes.data)==0
    return x
def fixture():
    # Force conflicts from repeated suffixes and distinct keys sharing the low 15 bits.
    n=256
    r=np.zeros((n,2169),np.int32)
    seq=np.arange(128,dtype=np.int32)%5
    for i in range(n):
        tokens=np.zeros(8,np.int32) if i<32 else seq[i%32:i%32+8]
        if i>=96:tokens=(np.arange(8)*7859+i*3333)%248320
        if i==0:tokens=np.zeros(8,np.int32)
        r[i,2152:2160]=tokens
        y=r[i,2016:2144].reshape(8,16)
        y[:,:8]=np.arange(8)
        y[:,8]=np.arange(8)-1;y[:,9]=np.arange(8);y[:,10]=tokens;y[:7,12]=1
        length=8 if i<32 else i%8+1
        r[i,2144:2152]=np.roll(tokens,-1);r[i,2144+length-1]=248319 if i>=32 else 0
        r[i,2168]=length
    return r
class Buffer:
    def __init__(self,r,dev):
        self.dev=dev
        self.n=n=len(r)
        self.stream=torch.cuda.current_stream(dev)
        self.s=self.stream.cuda_stream
        self.raw=torch.tensor(r.copy(),device=dev)
        self.out=self.raw[:,2016:2144].contiguous()
        self.packed=torch.zeros((n,7),dtype=torch.int32,device=dev)
        self.payload=torch.empty((n,17),dtype=torch.int32,device=dev)
        self.stats=torch.zeros(20,dtype=torch.int32,device=dev)
        self.pts=(self.raw.data_ptr(),self.out.data_ptr(),self.packed.data_ptr(),self.payload.data_ptr(),self.stats.data_ptr())
    def run(self,lib,kind='both',start=0,end=None):
        rbase,tbase,dbase,pbase,a=self.pts
        s=self.s
        build=lib.propose_tree;walk=lib.walk_tree
        for j in range(start,end or self.n):
            r=rbase+j*2169*4;p=pbase+j*68
            if kind!='walk' and build(tbase+j*512,r,r+112*4,r+1904*4,dbase+j*28,s):raise RuntimeError('build')
            if kind!='build' and walk(r+2016*4,r+2144*4,r+2152*4,p,p+32,p+64,a,s):raise RuntimeError('verify')
    def signature(self):
        return tuple(hashlib.sha256(x.cpu().numpy().tobytes()).digest() for x in (self.out,self.packed,self.payload,self.stats))
    def graph(self,lib,kind):
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=self.stream):self.run(lib,kind)
        return g
def validation(dev,tasks):
    rows=[]
    for name,src in tasks.items():
        b=Buffer(src,dev)
        kind='walk' if name=='repeat' else 'both'
        checkpoints=list(range(0,b.n,128))
        b.run(test,kind,0,1)
        history=[]
        for option in (0,1,7):
            boot(test,1,option,b.s)
            b.stats.zero_()
            for step,i in enumerate(checkpoints):
                b.run(test,kind,i,min(i+128,b.n))
                values=snapshot(test)
                if option==0:history.append(values)
                else:
                    err=np.count_nonzero(values!=history[step])
                    if err:raise AssertionError(('state',name,step,option,err))
        if name=='repeat':
            assert np.array_equal(b.payload.cpu().numpy()[:,16],src[:,2168])
            rows.append(dict(gpu=dev.index+3,task=name,arm=1,variant=7,windows=b.n,checkpoints=len(checkpoints),errors=0))
            continue
        for arm in (1,3):
            boot(ref,arm,0,b.s)
            b.stats.zero_()
            b.run(ref)
            original=b.signature()
            assert np.array_equal(b.payload.cpu().numpy()[:,16],src[:,2168])
            assert b.stats[0].item()==0
            for option in (0,1,2,4,6,7):
                boot(candidate,arm,option,b.s)
                b.stats.zero_();b.out.copy_(b.raw[:,2016:2144])
                b.run(candidate)
                trial=b.signature()
                assert trial==original,('path',name,arm,option,[x!=y for x,y in zip(trial,original)])
                rows.append(dict(gpu=dev.index+3,task=name,arm=arm,variant=option,windows=b.n,checkpoints=len(checkpoints) if arm==1 and option in (0,1,7) else 0,errors=0))
        print('checked',dev,name,b.n,len(checkpoints),flush=True)
    return rows
def timings(dev,scene):
    samples=[];results=[]
    for n,first,trials in [(128,840,13),(896,510,7)]:
        src=scene[first:first+n]
        b=Buffer(src,dev)
        for k,modes in [('build',[-1,0,2,4,6]),('walk',[-1,0,1]),('both',[-1,0,1,3,5,7])]:
            graphs={}
            for lib in (ref,candidate):
                boot(lib,3,0,b.s);b.run(lib,'both',0,8)
                graphs[lib]=b.graph(lib,k)
            for pair in range(trials):
                for v in (modes if pair%2==0 else modes[::-1]):
                    lib=candidate if v>=0 else ref
                    boot(lib,3,max(0,v),b.s)
                    g=graphs[lib]
                    if k=='build':b.run(lib,'walk',0,64)
                    g.replay()
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    start.record();g.replay();end.record();end.synchronize()
                    val=start.elapsed_time(end)*1000/n
                    samples.append(dict(gpu=dev.index+3,batch=n,kind=k,mode=v,pair=pair,us=val))
            def group(v):return [r['us'] for r in samples if r['batch']==n and r['kind']==k and r['mode']==v]
            old=group(-1)
            for v in modes:
                x=group(v)
                delta=[a-b for a,b in zip(old,x)]
                results.append(dict(gpu=dev.index+3,batch=n,kind=k,mode=v,us=round(st.median(x),5),save=round(st.median(delta),5),wins=sum(d>0 for d in delta),pairs=len(x)))
            print(dev,n,k,[(v,round(st.median(group(v)),4)) for v in modes],flush=True)
            del graphs
    return samples,results
tasks={k:Task(k).raw for k in ('seo','scene','jsonedit','guide')}
tasks['repeat']=fixture()
valid=[];samples=[];results=[]
for rank in (0,1):
    dev=torch.device('cuda',rank)
    with torch.cuda.device(dev):
        s=torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            valid+=validation(dev,tasks)
            save('validated.csv',valid)
            z,r=timings(dev,tasks['scene'])
            samples+=z;results+=r
            save('timings.csv',samples);save('times.csv',results)
        s.synchronize()
print('POLICY13 PASS',flush=True)
