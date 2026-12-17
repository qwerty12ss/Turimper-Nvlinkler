# Limit host allocation latency for this test process only.
import ctypes
assert ctypes.CDLL(None).prctl(41,1,0,0,0)==0
import faulthandler
faulthandler.dump_traceback_later(35,repeat=True)
from expanded import *
from copy import copy
class Series(Cap):
 def init(self,k,seq,s):
    self.graph={}
    with np.load(folder/f'all-{k}-{self.slots}.npz') as u:
        self.initial=torch.from_numpy(u['initial']).cuda()
        self.after=torch.from_numpy(u['after']).cuda()
        self.cpumap=torch.from_numpy(u['logical']).cuda().int()
        self.misses=int(u['after'][C.IDX,C.STAT+2].sum())
    for n in {32,len(seq)%32}-{0}:
        z=copy(self);z.side=[z]
        z.seq=torch.from_numpy(seq[:n]).cuda()
        z.mapped=torch.zeros_like(z.seq)
        z.x=b.X(z,b.logits(seq[:n]),self.initial.cpu().numpy(),trace=True)
        z.y=z.x.output(0);z.y.out.zero_()
        z.sidecalls=[(z.base+l,z.seq[i,l].data_ptr(),z.mapped[i,l].data_ptr()) for i in range(n) for l in (0,39)]
        z.run(s);s.synchronize()
        z.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(z.g,stream=s):z.run(s,False)
        z.meta.copy_(self.initial);z.g.replay()
        z.ev=[torch.cuda.Event(enable_timing=True) for i in (0,1)]
        for e in z.ev:e.record(s)
        s.synchronize()
        z.graph=None
        self.graph[n]=z
 def batch(self,x,seq,i,s,verify,ref=None):
    n=len(x);z=self.graph[n];e=i+n
    z.seq.copy_(seq);z.x.x.copy_(x)
    a,t=z.ev
    if not verify:a.record(s)
    z.g.replay()
    if not verify:
        t.record(s);t.synchronize()
        return a.elapsed_time(t)*1000/n
    b.verify(z.mapped[:,[0,39]].view(n,2,64),self.cpumap[i:e,[0,39]],(i,self.arm,'ends'))
    b.verify(z.y.out[:,1:39,b.MAPPED:b.MAPPED+64],self.cpumap[i:e,1:39],(i,self.arm,'map'))
    b.verify(z.y.out[:,1:39,b.IDS:b.IDS+64],seq[:,1:39].reshape(n,38,64),(i,self.arm,'ids'))
    if ref is not None:b.verify(z.y.out[:,:,:b.MAPPED],ref.graph[n].y.out[:,:,:b.MAPPED],(i,self.arm,'logical'))
def sequence(r,k,s,src,planes):
    seq=np.load(C.PERF/f'tp2-sm75-1213/T{k}/routes.npy').astype('i4')
    print('staging',r+1,k,len(seq),flush=True)
    ids=torch.from_numpy(seq).cuda()
    values=torch.full((*seq.shape[:-1],256),-16,dtype=torch.half,device='cuda')
    levels=torch.arange(8,0,-1,dtype=torch.half,device='cuda').expand_as(ids)
    values.scatter_(-1,ids.long(),levels)
    assert np.array_equal(values[:2].cpu().numpy(),b.logits(seq[:2]))
    print('staged',r+1,k,flush=True)
    cs=[Series(j,name,src,planes) for j,name in enumerate(('H18','B36','MS','B256','B256MS'))]
    for z in cs:z.init(k,seq,s)
    print('captured',r+1,k,flush=True)
    for loop in range(3):
        for z in cs:z.meta.copy_(z.initial)
        for i in range(0,len(seq),32):
            x=values[i:i+32];q=ids[i:i+32]
            if not loop:
                for z in cs:z.batch(x,q,i,s,True,cs[0])
            else:
                order=cs.copy();random.Random(k+i).shuffle(order)
                if loop==2:order.reverse()
                for pos,z in enumerate(order):
                    elapsed=z.batch(x,q,i,s,False)
                    rows.append(dict(k=k,gpu=r+1,repeat=loop,first=i,n=len(x),position=pos,arm=z.arm,us=elapsed))
        for z in cs:
            b.verify(z.meta,z.after,(r,k,z.arm,loop,'full state'))
            checked.append(dict(k=k,gpu=r+1,repeat=loop,arm=z.arm,windows=len(seq),miss=z.misses,metadata_diff=0,map_diff=0 if not loop else '',logical_diff=0 if not loop else ''))
        b.csvfile(F/'data/all-checks.csv',checked)
        if loop:b.csvfile(F/'data/all.csv',rows)
        print('pass',r+1,k,loop,'miss',[z.misses for z in cs],flush=True)
    for z in cs:z.graph.clear()
def rank(r,s):
    assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in torch.cuda.get_device_name(r)
    src=[];planes=[]
    for j,n in b.CHUNKS:
        print('plane',r+1,j,flush=True)
        a=np.memmap(b.SAMPLES/f'sample-jsonedit-{r}'/str(j),dtype='u1',mode='c',shape=(256,n))
        src.append(torch.from_numpy(a).pin_memory())
        del a
        planes.append(torch.zeros((256,n),dtype=torch.uint8,device='cuda'))
    for k in (128,256,512):
        sequence(r,k,s,src,planes)
        gc.collect();torch.cuda.empty_cache()
for r in [0,1]:
 with torch.cuda.device(r):
    s=torch.cuda.Stream(device=r)
    with torch.cuda.stream(s):rank(r,s)
    gc.collect();torch.cuda.empty_cache()
faulthandler.cancel_dump_traceback_later()
print('COMPLETE all',len(rows),flush=True)
