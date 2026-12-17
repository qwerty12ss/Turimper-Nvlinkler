from segments import *
from types import SimpleNamespace
import random,time,gc,ctypes as ct,importlib.util
import torch
K,N=map(lambda t:Path(os.environ[t]),('K','N'))
spec=importlib.util.spec_from_file_location('keep8',K/'keep8.py')
b=importlib.util.module_from_spec(spec);sys.modules['keep8']=b;spec.loader.exec_module(b)
assert C is b.C
runtime=ct.CDLL(str(Path((N/'runtime').read_text().strip())/'libstage.so'))
base=b.Keep(N/'.build/site/vllm/h12_keep.so',runtime)
trial=b.Keep(F/'src/route.so',runtime)
assert __debug__ and sys.argv[1] in ('cpu','cap','all')
if sys.argv[1]=='cpu':
 assert len(list(folder.glob('[0-9]*.npz')))==36
 print('replay files ready')
 sys.exit(0)
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['AUX_DEVICES'] and torch.cuda.device_count()==2
rng=random.Random(70931)
rows=[];checked=[]
class Cap:
 def __init__(self,id,arm,src,planes):
    n,both,self.opt=cases[arm];self.slots=setall(n,both)
    self.arm=arm;self.base=40*id
    self.meta=b.B.new_raw((40,2048));self.planes=planes;self.side=[self]
    for l in range(40):
        for lib in (base,trial):lib.bind(self.base+l,self.meta[l],int(C.SLOTS[l]),src,planes)
 def prepare(self,k,part):
    with np.load(folder/f'{k}-{part}-{self.slots}.npz') as u:
        self.seq=torch.from_numpy(u['x']).cuda()
        self.mapped=torch.empty_like(self.seq)
        self.x=b.X(self,b.logits(u['x']),u['initial'],trace=True)
        self.y=self.x.output(0);self.y.out.zero_()
        self.after=torch.from_numpy(u['after']).cuda()
        self.cpumap=torch.from_numpy(u['logical']).cuda()
        self.misses=int(u['miss'].sum())
        self.sidecalls=[(self.base+l,self.seq[i,l].data_ptr(),self.mapped[i,l].data_ptr()) for i in range(16) for l in (0,39)]
 def run(self,s,reset=True):
    if reset:self.meta.copy_(self.x.start)
    st=s.cuda_stream;call=trial.call if self.opt else base.call
    for i in range(self.x.n):
        b.check(base.ref(*self.sidecalls[2*i],st))
        for args,t,_,p in self.y.calls[i*38:(i+1)*38]:
            b.check(call(*args,t,p,self.opt or 4,st))
        b.check(base.ref(*self.sidecalls[2*i+1],st))
 def capture(self,s):
    self.run(s);s.synchronize()
    self.g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(self.g,stream=s):self.run(s)
    self.g.replay()
    self.events=[torch.cuda.Event(enable_timing=True) for i in (0,1)]
    for e in self.events:e.record(s)
    s.synchronize()
 def verify(self,ref):
    b.verify(self.meta,self.after,(self.arm,'all metadata'))
    b.verify(self.mapped[:,[0,39]].view(16,2,64),self.cpumap[:,[0,39]],(self.arm,'edges'))
    b.verify(self.y.out[:,1:39,b.MAPPED:b.MAPPED+64],self.cpumap[:,1:39],(self.arm,'map'))
    b.verify(self.y.out[:,1:39,b.IDS:b.IDS+64],self.seq[:,1:39].reshape(16,38,64),(self.arm,'ids'))
    b.verify(self.y.out[:,:,:b.MAPPED],ref.y.out[:,:,:b.MAPPED],(self.arm,'prob + logical'))
 def measure(self,s):
    a,z=self.events;a.record(s);self.g.replay();z.record(s);z.synchronize()
    return a.elapsed_time(z)*1000/16
def test(r,s):
    assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in torch.cuda.get_device_name(r)
    src=[];planes=[]
    for j,n in b.CHUNKS:
        src.append(torch.from_numpy(np.fromfile(b.SAMPLES/f'sample-jsonedit-{r}'/str(j),dtype='u1').reshape(256,n)).pin_memory())
        planes.append(torch.zeros((256,n),dtype=torch.uint8,device='cuda'))
    cs=[Cap(i,a,src,planes) for i,a in enumerate(cases)]
    # Only one graph active at a time. Transfers to shared planes are never read by GEMM here.
    for k in (128,256,512):
        for part in ('first','middle','last'):
            for z in cs:
                z.prepare(k,part);z.capture(s);z.verify(cs[0])
                checked.append(dict(k=k,gpu=r+1,part=part,arm=z.arm,extra=z.slots,miss=z.misses,map_diff=0,logical_diff=0,metadata_diff=0))
            b.csvfile(F/'data/cap-checks.csv',checked)
            print('verified',r+1,k,part,[z.misses for z in cs],flush=True)
            for _ in range(2):
                for z in cs:z.g.replay()
            s.synchronize()
            for i in range(9):
                order=cs.copy();rng.shuffle(order)
                for j,z in enumerate(order+order[::-1]):
                    rows.append(dict(k=k,gpu=r+1,case=part,length=16,block=i,order=j,arm=z.arm,us=z.measure(s)))
            for z in cs:
                z.verify(cs[0]);del z.g
            b.csvfile(F/'data/cap.csv',rows)
if __name__=="__main__":
 
 for r in [0,1]:
  with torch.cuda.device(r):
     s=torch.cuda.Stream(device=r)
     with torch.cuda.stream(s):test(r,s)
     gc.collect();torch.cuda.empty_cache()
 print('COMPLETE cap',len(rows),flush=True)
