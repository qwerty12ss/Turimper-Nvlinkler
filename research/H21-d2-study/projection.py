"""Latency and projection replay on spare GPUs. Never access a production GPU."""
import bench as b
from bench import t,os,sys,Path,init,np
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,matrix
tmp=Path(Path('root').read_text().strip())
assert tmp.name.startswith('d2cost.') and tmp.parent==Path('/dev/shm')
b.result_file="projection-bench.csv"
def probe():
    wire=t.randn(256,2048,dtype=t.float16,pin_memory=True)
    buf=t.empty_like(wire,device='cuda')
    b.probe('h2d_proj',lambda:buf.copy_(wire,non_blocking=True))
    out=t.empty((224,4176),dtype=t.uint8,device='cuda')
    host=t.empty_like(out,device='cpu',pin_memory=True)
    b.probe('d2h224x4176',lambda:host.copy_(out,non_blocking=True))
    wire_gpu=init((256,2048))
    b.probe('d2d_proj',lambda:buf.copy_(wire_gpu,non_blocking=True))
    def step(n):
        X=init((n,2048),1.)
        codes=init((n,16,256),.05)
        target=t.randint(0,16,(n,1),device='cuda')
        u=init((n,16),1.)
        p=wire_gpu.float();m=t.zeros_like(p);v=t.zeros_like(p)
        ref=t.full_like(target,-1/n,dtype=t.float32)
        def run():
            h=X@wire_gpu.T
            score=u+t.bmm(codes,h[:,:,None]).squeeze(-1)
            q=t.softmax(score,-1,dtype=t.float32).mul_(1/n)
            q.scatter_add_(1,target,ref)
            dh=t.bmm(q.half()[:,None,:],codes).squeeze(1)
            g=(dh.T@X).float()
            m.lerp_(g,.1);v.mul_(.99).addcmul_(g,g,value=.01)
            p.addcdiv_(m,v.sqrt().add_(1e-6),value=-.00004)
            wire_gpu.copy_(p)
            return wire_gpu
        b.probe('direct_adam'+str(n),run,12)
    step(128);step(224)
def main_bench():
    for dev in [0,1]:
        b.dev=dev
        t.cuda.set_device(dev)
        assert t.cuda.get_device_capability()==(7,5)
        b.st=t.cuda.Stream()
        with t.cuda.stream(b.st):probe()
        t.cuda.synchronize()
if not os.environ.get('DELAYED'):main_bench()
t.cuda.set_device(0)
t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
def tensor(k):
    x=t.from_numpy(np.array(matrix('candidate_selector.'+k),copy=True)).view(t.bfloat16)
    return x.float().half().cuda()
p0=tensor('hidden_projection.weight')
pr=tensor('predecessor_codebook')
su=tensor('successor_codebook')
def execute(d):
    n=int(d.mask.sum())
    hist=np.load(tmp/f'{d.name}-projection.npy',mmap_mode='r')
    def to(a):return t.from_numpy(np.ascontiguousarray(a)).cuda()
    h=to(d.m['hidden'][:n])
    ids=to(d.cand[:n]).long()
    anchor=to(d.m['ids'][:n,0]).long()
    raw=np.empty((4,n,7,16,16),'f')
    for first in range(0,n,512):
        sl=slice(first,min(first+512,n))
        batch=len(h[sl])
        pp=to(hist[first//32:first//32+16].copy())
        delta=pp-p0.float()
        if os.environ.get('DELAYED'):
            block=np.arange(first//32,first//32+len(pp))
            def stale(k):
                idx=np.maximum(0,(block-1)//k)*k
                assert (idx<=block).all() and (idx[block>0]<block[block>0]).all()
                return to(hist[idx])
            p=t.stack([p0[None].expand_as(pp),stale(1),stale(4),stale(16)],0).half()
        else:p=t.stack([p0[None].expand_as(pp),pp,p0+.25*delta,p0+4*delta],0).half()
        x=t.nn.functional.pad(h[sl],(0,0,0,0,0,len(pp)*32-batch)).view(len(pp),224,2048)
        f=t.matmul(x,p.transpose(-1,-2)).view(4,-1,7,256)[:,:batch]
        parent=t.cat([anchor[sl,None,None].expand(-1,1,16),ids[sl,:-1]],1)
        pred=pr[parent]
        succ=su[ids[sl]].reshape(-1,16,256).float().transpose(1,2)
        def edge(v):
            rows=(pred*v.unsqueeze(-2)).reshape(-1,16,256).float()
            return (t.bmm(rows[:,:,:128],succ[:,:128])+t.bmm(rows[:,:,128:],succ[:,128:])).view(batch,7,16,16)
        ref=edge(f[0])
        base=to(d.m['scores'][sl])
        # Preserve archival scoring and perturb only the projection's contribution.
        raw[0,sl]=base.cpu().numpy()
        for a in range(1,4):raw[a,sl]=(base+(edge(f[a])-ref)).cpu().numpy()
    assert np.isfinite(raw).all() and (raw[:,:32]==raw[:1,:32]).all()
    np.save(tmp/(d.name+('-stale.npy' if os.environ.get('DELAYED') else '-direct.npy')),raw)
    print(d.name,n,flush=True)
for d in samples(['test','hold','train']):
    if d.name!='ledger':execute(d)
