"""Interleaved CUDA Graph tests of early vs late join, separate from actual window latency."""
from convbench import Conv,trials
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from ready import T,Z,wt,Probe,ref,torch,test,check,save,np
import gc
import vllm._custom_ops
F=torch.nn.functional
arms=['A','J','K','JK']
class Layers(Probe):
 def init(self,k):
    r=self.rank
    self.conv=Conv(r)
    self.conv.prepare(4,True)
    self.stream2=torch.cuda.Stream()
    self.xx=self.data[4].view(torch.float16).reshape(8,2048)
    self.outs=torch.empty((38,8,2048),device='cuda',dtype=torch.float16)
    self.side=torch.empty_like(self.xx)
    self.buf=torch.empty_like(self.xx)
    self.gate=self.xx.new_empty((8,1))
    self.sig=torch.empty_like(self.gate)
    self.sh=torch.empty_like(self.xx)
    self.act=self.xx.new_empty(8,256)
    self.gg=self.xx.new_empty(8,512)
    self.logits=self.xx.new_empty(8,256)
    self.weights=[]
    self.args=(*self.common,self.out['ref']['act'].data_ptr(),self.ptr[8],self.ptr[9],self.ptr[13],self.ptr[14],self.ptr[15],self.ptr[1])
    for i in range(1,39):
        def read(n):
            key=f'model.language_model.layers.{i}.mlp.{n}.weight'
            t=torch.from_numpy(np.array(wt(key))).view(torch.bfloat16)
            return t.to(device='cuda',dtype=torch.float16)
        gate,up=[read('shared_expert.'+n+'_proj').chunk(2)[r] for n in ('gate','up')]
        down=read('shared_expert.down_proj').chunk(2,dim=1)[r].contiguous()
        self.weights.append((torch.cat((gate,up)),down,read('shared_expert_gate'),read('gate')))
    self.s.synchronize()
 def go(self,arm,proxy):
    self.conv.launch('k4' if 'K' in arm else 'ref')
    early='J' in arm
    for i,(up,down,gate,router) in enumerate(self.weights):
        self.stream2.wait_stream(self.s)
        with torch.cuda.stream(self.stream2):
            F.linear(self.xx,up,out=self.gg)
            torch.ops._C.silu_and_mul(self.act,self.gg)
            F.linear(self.act,down,out=self.side)
            F.linear(self.xx,gate,out=self.gate)
            if not early:
                torch.sigmoid(self.gate,out=self.sig)
                torch.mul(self.sig,self.side,out=self.sh)
        if proxy:
            F.linear(self.xx,router,out=self.logits)
            torch.topk(self.logits,8,dim=1)
        self.apply('ref',False)
        out=self.outs[i]
        if early:
            self.s.wait_stream(self.stream2)
            check(test(self.gate.data_ptr(),self.side.data_ptr(),None,*self.args,out.data_ptr(),None,1,self.s.cuda_stream))
        else:
            check(ref.paired2(*self.args,self.buf.data_ptr(),None,111182,self.s.cuda_stream))
            self.s.wait_stream(self.stream2)
            torch.add(self.sh,self.buf,out=out)
 def capture(self,proxy):
    with torch.cuda.device(self.rank),torch.cuda.stream(self.s):
        for arm in arms:
            self.go(arm,proxy)
            self.s.synchronize()
            g=self.graphs[arm]=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=self.s):self.go(arm,proxy)
        for arm in arms:
            c=self.conv
            c.raw.copy_(c.gold);c.terms.zero_();c.hist.fill_(float('nan'));c.offsets.fill_(-9)
            self.outs.fill_(float('nan'))
            self.graphs[arm].replay()
            outputs=[self.outs,c.terms,c.hist,c.offsets,c.raw]
            assert torch.isfinite(self.outs).all() and torch.isfinite(c.hist).all()
            if arm=='A':base=[x.clone() for x in outputs]
            for j,(x,y) in enumerate(zip(outputs,base)):
                assert torch.equal(x.view(torch.uint8),y.view(torch.uint8)),(self.rank,proxy,arm,j)
        self.s.synchronize()
def run(k):
 ts=[]
 for r in range(2):
    with torch.cuda.device(r):
        s=torch.cuda.Stream()
        with torch.cuda.stream(s):
            obj=Layers(k,r,s,{'ref':ref})
            obj.init(k)
            ts.append(obj)
 for proxy in (False,True):
    for obj in ts:obj.capture(proxy)
    print('bits PASS',k,proxy,flush=True)
    trials(arms,ts,1,39,rows,str(k)+('_gate' if proxy else '_direct'),'multi.csv',warm=4)
torch.manual_seed(13151)
rows=[]
for k in (128,256,512):
 run(k)
 gc.collect()
 torch.cuda.empty_cache()
