from bench import *
import hcfast as ref
src=Path(os.environ['p'])/'tp2-hc-g-1214'
fuse=C.CDLL(str(T/'hw/fuse.so')).fuse18
fuse.argtypes=[I]+[P]*6+[I,P];fuse.restype=I
modes=['base']+[str(i) for i in range(12)]
dims=json.loads((src/'hc-weights-0.json').read_text())
p=ref.ptr
N=78
class HC:
 def __init__(self,r):
    self.rank=r;self.s=torch.cuda.Stream(device=r)
    with torch.cuda.device(r),torch.cuda.stream(self.s):
        weights=np.memmap(src/f'hc-weights-{r}.bin',mode='r',dtype='<f2')
        pos=0
        self.ws=[];invalid=torch.zeros(1,device='cuda',dtype=torch.int32)
        for i,_,_,_,shapes in dims:
            for shape in shapes:
                end=pos+int(np.prod(shape))
                if len(shape)==2 and shape[1]==8192 and 2<=i<80:
                    self.ws.append(ref.xpack(torch.from_numpy(weights[pos:end].copy()).view(*shape).cuda(),invalid))
                pos=end
        assert len(self.ws)==N and pos==len(weights) and not invalid.item()
        self.x=torch.empty((N,8,8192),device='cuda',dtype=torch.float16)
        self.lo=self.x.new_empty((N,8,256));self.inj=self.x.new_empty((N,8,4))
        self.temp=self.x.new_empty((8,8,272));self.flag=torch.zeros(32,dtype=torch.int32,device='cuda')
        self.args=[(p(self.x[i]),p(w),p(self.temp),p(self.flag),p(self.lo[i]),p(self.inj[i]),len(w),ref.stream()) for i,w in enumerate(self.ws)]
        self.graphs={}
        print('hc',r,set(map(len,self.ws)))
        for v in modes:
            g=self.graphs[v]=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=self.s):
                for args in self.args:
                    if v=='base':
                        x,w,a,_,l,j,n,s=args
                        ref.check(ref.fast.rundn(x,w,a,n,28,8,s))
                        ref.check(ref.fast.finishx(a,l,j,n,2,s))
                    else:ref.check(fuse(int(v),*args))
        self.s.synchronize()
 def check(self,k):
    with torch.cuda.device(self.rank),torch.cuda.stream(self.s):
        snap=np.memmap(src/f'snap-0-{k*1024}.bin',mode='r',dtype='<f2').reshape(81,-1)
        x=torch.from_numpy(snap[2:80,:65536].copy()).cuda().view(N,8,4,2048).float()
        self.x.copy_((x*torch.rsqrt(x.square().mean(3,keepdim=True)+1e-6)).view_as(self.x).half())
        self.flag.fill_(-8)
        bad=set()
        for v in modes:
            self.lo.fill_(float('nan'));self.inj.zero_()
            self.graphs[v].replay()
            if v=='base':
                a=self.lo.clone();b=self.inj.clone()
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
            else:
                da=(tensorbits(self.lo)!=tensorbits(a)).sum().item()
                db=(tensorbits(self.inj)!=tensorbits(b)).sum().item()
                if da or db:print('mismatch',v,self.rank,k,da,db);bad.add(v)
            assert not (self.flag%8).any().item()
        self.a=a;self.b=b
        return bad
 def repeat(self,good):
    with torch.cuda.device(self.rank),torch.cuda.stream(self.s):
        for v in good:
            for i in range(5):self.graphs[v].replay()
            for a,b in [(self.lo,self.a),(self.inj,self.b)]:assert torch.equal(tensorbits(a),tensorbits(b))
            assert not (self.flag%8).any().item()
if __name__=='__main__':
    ranks=[HC(i) for i in range(2)]
    rows=[]
    for k in (128,256,512):
        bad=set().union(*(r.check(k) for r in ranks))
        good=[name for name in modes if name not in bad]
        trials(good,ranks,1,33,rows,k,'hc.csv',warm=6)
        for r in ranks:r.repeat(good)
