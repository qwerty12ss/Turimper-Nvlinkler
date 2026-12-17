from data18 import *
import torch,random
import gdn_conv as original
from conv19 import combined,histwide
from bench import trials
N=30
cs=6635520
modes=['ref','k1','k2','k4','s32','s64','s128','s256']
class Conv:
 def __init__(self,r):
    self.rank=r;self.s=torch.cuda.Stream(device=r)
    self.graphs={}
    with torch.cuda.device(r),torch.cuda.stream(self.s):
        def half(*dims):return torch.randn((N,*dims),device='cuda',dtype=torch.float16)
        self.x=half(8,6144)[:,:,:4096]
        self.bank=torch.empty((N,cs+40960),device='cuda',dtype=torch.float16)
        self.raw=self.bank[:,cs:]
        self.raw.normal_();self.gold=self.raw.clone()
        self.hist=half(11,4096);self.weight=half(4096,4)
        self.terms=torch.zeros((N,128*260+18),device='cuda',dtype=torch.float32)
        self.offsets=torch.zeros((N,8),device='cuda',dtype=torch.int64)
        self.A=half(16).float();self.bias=half(16)
        self.a=half(8,16);self.b=half(8,16)
        self.prev=torch.tensor([1],device='cuda',dtype=torch.int32)
        self.indices=torch.tensor([1,4,3,7,8,2,6,5],device='cuda',dtype=torch.int32)
        self.tree=torch.zeros((8,16),device='cuda',dtype=torch.int32)
        self.prepare(1,False)
        self.layers=[]
        for i in range(N):
            t=self.terms[i]
            args=(self.hist[i],self.weight[i],self.tree,self.A[i],self.bias[i],self.a[i],self.b[i],self.indices,self.prev,t,t[-18:].view(torch.int64))
            self.layers.append((self.bank[i],self.x[i],args,self.offsets[i]))
        for mode in modes:
            try:
                entry=self.launch(mode)
                self.s.synchronize()
                print('compiled',r,mode,entry.n_regs,entry.n_spills,flush=True)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=self.s):self.launch(mode)
                self.graphs[mode]=g
            except Exception as e:
                if mode=='ref':raise
                print('compile failure',mode,str(e)[:640],flush=True)
        self.s.synchronize()
 def prepare(self,n,branch):
    self.prev.fill_(n)
    for t in range(8):
        path=[t]
        while path[0]>0:path.insert(0,(path[0]-1)//2 if branch else path[0]-1)
        slots=([0,1,2]+[3+v for v in path[:-1]])[-3:]
        self.tree[t,10:13].copy_(self.tree.new_tensor(slots))
 def launch(self,mode):
    for st,x,args,ho in self.layers:
        if mode.startswith('k'):
            m=int(mode[1:])
            entry=combined[(33,)](st,x,*args,ho,262144,16,16,cs,x.stride(0),128**-0.5,m,num_warps=m*4,num_stages=1)
        else:
            if mode=='ref':
                entry=original.hist_update[(32,)](st,x,args[0],self.prev,self.indices,cs,1,4096,x.stride(0),ho)
            else:
                d=int(mode[1:])
                entry=histwide[(4096//d,)](st,x,args[0],self.prev,self.indices,cs,x.stride(0),ho,d,num_warps=min(4,d//32))
            original.prepare_terms[(257,)](*args,262144,16,16,128**-0.5,num_warps=4,num_stages=1)
    return entry
 def verify(self):
    bad=set(modes)-set(self.graphs)
    with torch.cuda.device(self.rank),torch.cuda.stream(self.s):
        for n in range(1,9):
            for branch in [False,True]:
                self.prepare(n,branch)
                for mode in modes:
                    if mode in bad:continue
                    self.raw.copy_(self.gold);self.terms.zero_();self.hist.fill_(float('nan'));self.offsets.fill_(-9)
                    self.graphs[mode].replay()
                    vals=[self.raw,self.hist,self.terms,self.offsets]
                    if mode=='ref':
                        assert torch.isfinite(self.hist).all()
                        gold=[v.clone() for v in vals]
                    for j,(a,b) in enumerate(zip(vals,gold)):
                        d=int((a.view(torch.uint8)!=b.view(torch.uint8)).sum())
                        if d:
                            print('bit difference',self.rank,mode,n,branch,j,d,flush=True);bad.add(mode);break
        return bad
if __name__=='__main__':
    torch.manual_seed(1973)
    ranks=[Conv(i) for i in range(2)]
    bad=set.union(*(r.verify() for r in ranks))
    print('rejected',bad,flush=True)
    good=[m for m in modes if m not in bad]
    assert good[0]=='ref' and len(good)>1
    trials(good,ranks,1,81,[],'conv30','conv.csv',warm=8)
