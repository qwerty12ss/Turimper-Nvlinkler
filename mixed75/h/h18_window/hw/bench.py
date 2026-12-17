from data18 import *
import torch,ctypes as C,random,gc
sys.path.insert(0,str(Z))
import static15 as st,p13
lib=C.CDLL(str(T/'hw/mat.so'))
P=C.c_void_p;I=C.c_int
fn=lib.run18;fn.argtypes=[I]+[P]*4+[I,P];fn.restype=I
head=C.CDLL(str(T/'hw/head.so')).h18
head.argtypes=[I]+[P]*6;head.restype=I
def load(k,dev):
    return torch.from_numpy(np.array(wt('model.language_model.layers.'+k+'.weight') if k!='head' else wt('lm_head.weight'))).view(torch.bfloat16).to(device=dev,dtype=torch.float16)
def bank(key,rank):
    def get(k):return load(k,rank)
    def part(k):return get(k).chunk(2)[rank]
    if key=='head':return part(key).clone()
    if key=='qkvz':
        q,k,v=get('12.linear_attn.in_proj_qkv').split([2048,2048,4096])
        return torch.cat([a.chunk(2)[rank] for a in (q,k,v,get('12.linear_attn.in_proj_z'))])
    if key=='qsa':
        a=[part('3.self_attn.'+k+'_proj') for k in ('q','k','v')]
        f=get('3.self_attn.indexer.index_qk_proj')
        return torch.cat(a+[f[:5248-sum(map(len,a))]])
    return get('12.linear_attn.out_proj').chunk(2,dim=1)[rank].contiguous()
def tensorbits(t):return t.view(torch.int16)
def trials(modes,ranks,inner,reps,rows,key,file,warm=3):
    rng=random.Random(18019)
    for it in range(-warm,reps):
        order=list(modes);rng.shuffle(order);batch=[]
        for name in order:
            ev=[]
            for r in ranks:
                with torch.cuda.device(r.rank),torch.cuda.stream(r.s):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record();r.graphs[name].replay();b.record()
                    ev.append((a,b))
            batch.append((name,ev))
        for r in ranks:r.s.synchronize()
        if it<0:continue
        times={name:[a.elapsed_time(b)*1000/inner for a,b in ev] for name,ev in batch}
        for name,t in times.items():
            rows.append(dict(key=key,rep=it,mode=name,us0=t[0],us1=t[1] if len(t)>1 else None,us=max(t),delta=max(times[modes[0]])-max(t)))
    vals={name:round(float(np.median([r['us'] for r in rows if r['key']==key and r['mode']==name])),3) for name in modes}
    print(key,vals[modes[0]],sorted(vals.items(),key=lambda x:x[1]),flush=True)
    save(file,rows)
class Bench:
 def __init__(self,key,rank):
    self.rank=rank
    self.s=torch.cuda.Stream(device=rank);self.graphs={}
    with torch.cuda.device(rank),torch.cuda.stream(self.s):
        self.w=w=bank(key,rank);self.n=n=len(w)
        assert w.shape==({'out':2048,'qkvz':6144,'head':124160,'qsa':5248}[key],2048),w.shape
        self.z=p13.pack(w)
        assert torch.equal(tensorbits(w),tensorbits(p13.unpack(self.z)))
        self.z12,self.meta,self.side=st.pack(w,1)
        if key=="head":assert self.meta.min().item()>=0
        self.x=torch.empty((8,2048),device='cuda',dtype=torch.half)
        self.scratch=torch.empty_like(self.x);self.y=self.x.new_empty((8,n))
        self.base=self.x.data_ptr(),self.z.data_ptr(),self.y.data_ptr()
        print('packed',rank,key,w.shape,self.side.shape,flush=True)
 def run(self,name):
    x,z,y=self.base;stream=self.s.cuda_stream
    if name=='base':
        torch.nn.functional.linear(self.x,self.w,out=self.y);return
    j=int(name[1:])
    if name[0]=='s':
        rc=st.gemm(j%16,x,self.z12.data_ptr(),self.meta.data_ptr(),self.side.data_ptr(),y,self.n,2048,j//16,0,stream)
    elif name[0]=='h':
        rc=head(j,x,self.scratch.data_ptr(),self.z12.data_ptr(),self.meta.data_ptr(),y,stream)
    elif name[0]=='p':
        rc=p13.fn(j,x,z,y,self.n,2048,8,stream)
    else:rc=fn(j,x,self.scratch.data_ptr(),z,y,self.n,stream)
    assert rc==0,(name,rc)
 def check(self,modes,inner):
    bad=set()
    with torch.cuda.device(self.rank),torch.cuda.stream(self.s):
        for i,scale in enumerate([1.,.00001,32.,1./1024]):
            self.x.normal_().mul_(scale)
            y=torch.nn.functional.linear(self.x,self.w)
            assert torch.isfinite(y).all()
            for name in modes:
                self.y.fill_(float('nan'));self.run(name)
                dif=tensorbits(self.y)!=tensorbits(y)
                if dif.any():
                    print('mismatch',name,i,dif.sum().item(),(self.y-y).abs().max().item(),flush=True)
                    bad.add(name)
        for name in modes:
            if name in bad:continue
            g=self.graphs[name]=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=self.s):
                for _ in range(inner):self.run(name)
            g.replay()
            assert torch.equal(tensorbits(y),tensorbits(self.y)),name
    return bad
def main():
    assert torch.cuda.device_count()==2
    torch.manual_seed(18018)
    modes=['base','p1','p2','p3','p7','s9','s25','s29','s24']+['m'+str(i) for i in [*range(9),10,11,12,13]]
    rows=[]
    for key in sys.argv[1:] or ('qkvz','out','qsa','head'):
        inner=3 if key=='head' else 48
        if key=='head':modes=modes+['h'+str(i) for i in range(16)]
        ranks=[Bench(key,i) for i in range(2)]
        bad=set().union(*(r.check(modes,inner) for r in ranks))
        assert not 'base' in bad
        good=[name for name in modes if name not in bad]
        trials(good,ranks,inner,13,rows,key,'mat.csv')
        del ranks;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
