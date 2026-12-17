"""Measure the fork at W2-ready AND shared dot-ready, with existing TP2 captures."""
from data18 import *
import ctypes as C,random
sys.path.insert(0,str(T.parent/'H13-lab/kernels'))
from bench_w13 import Trial,check,bind,routes,torch,INNER
ref=bind(Z/'h12_pairmix.so')
lib=C.CDLL(str(T/'hw/join.so'))
test=lib.joined
test.argtypes=[C.c_void_p]*3+ref.paired2.argtypes
test.restype=C.c_int
lib.exhaustive.argtypes=[C.c_void_p]*3
variants=[0,1,2,3,4]; rng=random.Random(13717);rows=[]
torch.manual_seed(1914)
class Probe(Trial):
 def setup(self):
    p=self.ptr
    y=self.out['ref']
    self.a,self.y=y['w2'],y['sum']
    self.side=torch.randn_like(self.y)
    self.gate=torch.randn((8,1),device=self.y.device,dtype=torch.float16)*3
    self.buf=torch.empty_like(self.y)
    self.sig=torch.empty_like(self.gate)
    self.sh=torch.empty_like(self.y)
    self.stream2=torch.cuda.Stream()
    self.args=(*self.common,y['act'].data_ptr(),p[8],p[9],p[13],p[14],p[15],p[1])
    self.ext=(self.gate.data_ptr(),self.side.data_ptr(),self.buf.data_ptr(),*self.args,self.y.data_ptr())
    x=torch.arange(65536,dtype=torch.int32,device='cuda').short().view(torch.float16)
    z=torch.full_like(x,float('nan'))
    check(lib.exhaustive(x.data_ptr(),z.data_ptr(),self.s.cuda_stream))
    valid=torch.isfinite(x)
    diff=int((torch.sigmoid(x).view(torch.int16)[valid]!=z.view(torch.int16)[valid]).sum())
    print('Sigmoid',self.rank,int(valid.sum()),'bit mismatches',diff,flush=True)
    assert diff==0
    for v in variants:
      self.down(v,False)
    self.s.synchronize()
    for v in variants:
        g=self.graphs[v,'join']=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=self.s):
             for i in range(INNER):self.down(v,False)
        g.replay()
    self.s.synchronize()
 def down(self,v,audit):
    stamp=self.a.data_ptr() if audit else None
    if v==0:
        self.stream2.wait_stream(self.s)
        with torch.cuda.stream(self.stream2):
            torch.sigmoid(self.gate,out=self.sig)
            torch.mul(self.sig,self.side,out=self.sh)
    if v in (0,3):
        check(ref.paired2(*self.args,self.buf.data_ptr(),stamp,111182,self.s.cuda_stream))
    if v==0:
        self.s.wait_stream(self.stream2)
        torch.add(self.sh,self.buf,out=self.y)
    else:
        check(test(*self.ext,stamp,v,self.s.cuda_stream))
 def bits(self,plan):
    self.load(plan);self.apply('ref',True,True)
    audit=self.a.clone()
    gold=torch.sigmoid(self.gate)*self.side+self.y
    assert torch.isfinite(gold).all() and torch.isfinite(audit).all()
    for v in variants:
        self.y.fill_(float('nan'));self.a.fill_(float('nan'))
        self.down(v,True)
        assert torch.equal(self.a.view(torch.int16),audit.view(torch.int16)),(self.rank,v,'intermediate')
        assert torch.equal(self.y.view(torch.int16),gold.view(torch.int16)),(self.rank,v,'sum')
        self.y.fill_(float('nan'));self.graphs[v,'join'].replay()
        assert torch.equal(self.y.view(torch.int16),gold.view(torch.int16)),(self.rank,v,'graph')
def run(k):
 ts=[]
 for r in range(2):
    with torch.cuda.device(r):
        s=torch.cuda.Stream()
        with torch.cuda.stream(s):
            x=Probe(k,r,s,{'ref':ref});x.setup();ts.append(x)
 for (a,pa),(b,pb) in zip(routes(k,0),routes(k,1)):
    assert a==b
    for x,plan in zip(ts,[pa,pb]):
        with torch.cuda.device(x.rank),torch.cuda.stream(x.s):x.bits(plan)
    cap=a['source']=='capture'
    part=[]
    for it in range(-4,53 if cap else 7):
        order=variants.copy();rng.shuffle(order);d={}
        for v in order:
            for x in ts:x.begin(v,'join')
            d[v]=[x.end() for x in ts]
        if it>=0:
            for v in variants:part.append(dict(**a,op='join',rep=it,mode=v,t0=d[v][0],t1=d[v][1],us=max(d[v]),delta=max(d[0])-max(d[v])))
    rows.extend(part)
    if cap:print(k,a['u'],[(v,round(float(np.median([i['delta'] for i in part if i['mode']==v])),3)) for v in variants],flush=True)
 save('join.csv',rows)
 print('bits PASS',k,50*len(ts)*len(variants))
for k in (128,256,512):run(k)
