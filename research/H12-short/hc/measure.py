from pathlib import Path
import os,json,numpy as np,torch,sys,ctypes as C,statistics as st,csv,random
home=Path(__file__).parent.resolve()
sys.path.insert(0,os.environ['ek'])
import hcfast as ref
src=Path(os.environ['p'])/'tp2-hc-g-1214'
fn=C.CDLL(str(home/'finish.so')).finish12
P=C.c_void_p
fn.argtypes=[P,P,P,C.c_int,C.c_int,P]
def one(rank):
    torch.cuda.set_device(rank)
    assert '2080 Ti' in torch.cuda.get_device_name()
    torch.manual_seed(776+rank)
    rows=[]
    snaps=[np.memmap(src/f'snap-{rank}-{sz*1024}.bin',mode='r',dtype='<f2').reshape(81,-1) for sz in (128,256,512)]
    weights=np.memmap(src/f'hc-weights-{rank}.bin',mode='r',dtype='<f2')
    dims=json.loads((src/f'hc-weights-{rank}.json').read_text())
    offset=0
    for i,_,_,_,shapes in dims[:9]:
        tensors=[]
        for shape in shapes:
            end=offset+int(np.prod(shape))
            tensors.append(torch.from_numpy(weights[offset:end].copy()).view(*shape).cuda());offset=end
        norm,down,up=tensors
        inputs=torch.from_numpy(snaps[i%3][i,:65536].copy()).view(8,8192).cuda()
        # Real residual sample and weights, with local normalization to activate the full projection.
        normed=inputs.view(8,4,2048).float()
        x=(normed*torch.rsqrt(normed.square().mean(2,keepdim=True)+1e-6)).view(8,8192).half().contiguous()
        rows.append((x,ref.pack(down),ref.pack(up)))
    stream=torch.cuda.current_stream()
    def finish(p,k):
        if k<0:return ref.finish(p)
        n=p.shape[-1];l=p.new_empty((8,256));inj=p.new_empty((8,4)) if n>256 else None
        assert not fn(ref.ptr(p),ref.ptr(l),ref.ptr(inj),n,k,stream.cuda_stream)
        return l,inj
    def equal(a,b):
        if a is None:assert b is None
        else:assert torch.equal(a.view(torch.int16),b.view(torch.int16))
    opts=list(range(-1,14));saved=[]
    for n in (256,272):
        for std in (1e-4,.5,3.,128.):
            p=torch.randn((8,8,n),dtype=torch.float16,device='cuda')*std
            p[:,:,::13]=0
            expected=finish(p,-1)
            for k in opts:
                for a,b in zip(expected,finish(p,k)):equal(a,b)
    for x,d,u in rows:
        p=ref.parts(x,d,3);saved.append(p)
        l,j=finish(p,-1);y=ref.up(l,u,x,3)
        for k in opts:
            a,b=finish(p,k)
            equal(l,a);equal(j,b);equal(y,ref.up(a,u,x,3))
    stats=[]
    for phase in ('finish','full'):
        def invoke(k):
            for i,(x,d,u) in enumerate(rows):
                p=ref.parts(x,d,3) if phase=='full' else saved[i]
                l,inj=finish(p,k)
                if phase=='full':ref.up(l,u,x,3)
        graphs={}
        for k in opts:
            invoke(k);g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):invoke(k)
            graphs[k]=g
        for i in range(10):
            for g in graphs.values():g.replay()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        def timing(k):
            n=16 if phase=='finish' else 5
            start.record()
            for i in range(n):graphs[k].replay()
            end.record();end.synchronize()
            return start.elapsed_time(end)*1e3/(len(rows)*n)
        r=random.Random(6328)
        for trial in range(21):
            order=list(range(14));r.shuffle(order)
            for k in order:
                ab=[-1,k,k,-1] if r.getrandbits(1) else [k,-1,-1,k]
                sample=[timing(i) for i in ab]
                a,b=[st.mean(s for n,s in zip(ab,sample) if n==j) for j in [-1,k]]
                stats.append(dict(gpu=rank+3,phase=phase,k=k,trial=trial,baseline=a,test=b,saved=a-b,bitdiff=0))
    with open(home/f'{sys.argv[1]}-{rank}.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=stats[0]);out.writeheader();out.writerows(stats)
    for phase in ('finish','full'):
        print(rank,phase,sorted((round(st.median([s['saved'] for s in stats if s['phase']==phase and s['k']==k]),4),k) for k in range(14))[-5:])
if __name__=='__main__':
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==2
    for rank in [0,1]:
        with torch.cuda.device(rank),torch.cuda.stream(torch.cuda.Stream(device=rank)):one(rank)
