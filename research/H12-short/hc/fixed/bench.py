from pathlib import Path
import os,json,numpy as np,torch,sys,ctypes as C,statistics as st,csv,random
home=Path(__file__).parent.resolve()
sys.path[:0]=[os.environ['er3'],str(home.parents[1]/'draftmath/p13')]
import hcfast as ref
import p13
src=Path(os.environ['p'])/'tp2-hc-g-1214'
assert Path(ref.__file__).parent==Path(os.environ['er3'])
lib=C.CDLL(str(home/'hcx.so'))
lib.runup.argtypes=ref.lib.runup.argtypes
lib.rundn.argtypes=ref.lib.rundn.argtypes
p=ref.ptr
def equal(a,b):
    if a is None:assert b is None
    else:assert torch.equal(a.view(torch.int16),b.view(torch.int16)),int((a.view(torch.int16)!=b.view(torch.int16)).sum())
def one(rank):
    torch.cuda.set_device(rank)
    assert '2080 Ti' in torch.cuda.get_device_name()
    torch.manual_seed(986+rank)
    rows=[]
    snaps=[np.memmap(src/f'snap-{rank}-{sz*1024}.bin',mode='r',dtype='<f2').reshape(81,-1) for sz in (128,256,512)]
    weights=np.memmap(src/f'hc-weights-{rank}.bin',mode='r',dtype='<f2')
    dims=json.loads((src/f'hc-weights-{rank}.json').read_text())
    stream=torch.cuda.current_stream()
    def down(x,w,i):
        if i<0:return ref.parts(x,w,3)
        n=w.shape[0]
        parts=x.new_empty((8,8,n))
        ref.check(lib.rundn(p(x),p(w),p(parts),n,i,8,stream.cuda_stream))
        return parts
    def up(x,w,xn,i,audit=False):
        if i<0:return ref.up(x,w,xn,3,audit)
        y=x.new_empty((8,2048)); g=torch.empty_like(xn) if audit else None
        a=torch.empty_like(xn,dtype=torch.float32) if audit else None
        ref.check(lib.runup(p(x),p(w),p(xn),p(y),p(g),p(a),i,stream.cuda_stream))
        return (y,g,a) if audit else y
    offset=0
    for i,_,_,_,shapes in dims:
        tensors=[]
        for shape in shapes:
            end=offset+int(np.prod(shape))
            tensors.append(torch.from_numpy(weights[offset:end].copy()).view(*shape).cuda());offset=end
        norm,d,u=tensors
        inputs=torch.from_numpy(snaps[i%3][i,:65536].copy()).view(8,8192).cuda()
        r=inputs.view(8,4,2048).float()
        x=(r*torch.rsqrt(r.square().mean(2,keepdim=True)+1e-6)).view(8,8192).half().contiguous()
        dp,upk=p13.pack(d),p13.pack(u)
        equal(p13.unpack(dp),d);equal(p13.unpack(upk),u)
        db,ub=ref.pack(d),ref.pack(u)
        z=down(x,db,-1);lo,inj=ref.finish(z)
        assert torch.isfinite(lo).all()
        ans=up(lo,ub,x,-1,True)
        for t in range(16):
            parts=down(x,dp,t)
            equal(parts,z)
            l,j=ref.finish(parts);equal(l,lo);equal(inj,j)
        for t in range(8):
            for a,b in zip(ans,up(lo,upk,x,t,True)):equal(a,b)
            equal(ans[0],up(lo,upk,x,t))
        rows.append((x,db,ub,dp,upk,lo))
    print('EXACT',rank,len(rows),'weights and all projection stages',flush=True)
    for scale in (.000001,.25,3.,128.,512.):
        x,db,ub,dp,upk,lo=rows[rank]
        x=(torch.randn_like(x)*scale).contiguous()
        ln=(torch.randn_like(lo)*scale).contiguous()
        x[:,::113]=0.;ln[:,::29]=-0.
        for t in range(16):equal(down(x,db,-1),down(x,dp,t))
        for t in range(8):
            for a,b in zip(up(ln,ub,x,-1,True),up(ln,upk,x,t,True)):equal(a,b)
    def step(row,i,k,phase):
        x,db,ub,dp,upk,lo=row
        if phase!='up':
            z=down(x,db if i<0 else dp,i)
            if phase=='down':return z
            lo,_=ref.finish(z)
        return up(lo,ub if k<0 else upk,x,k)
    def graph(seq,ij,phase):
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            for row in seq:step(row,*ij,phase)
        g.replay()
        return g
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    def timing(g):
        start.record()
        for i in range(3):g.replay()
        end.record();end.synchronize()
        return start.elapsed_time(end)*1e3/3
    rng=random.Random(6328+rank)
    stats=[]
    def tour(seq,phase,options,n,group):
        control=(-1,-1)
        graphs={ij:graph(seq,ij,phase) for ij in options+[control]}
        for _ in range(8):timing(graphs[control])
        saves={ij:[] for ij in options}
        for trial in range(n):
            rng.shuffle(options)
            for ij in options:
                ab=[control,ij,ij,control] if rng.getrandbits(1) else [ij,control,control,ij]
                sample=[timing(graphs[u]) for u in ab]
                a,b=[st.mean(s for n,s in zip(ab,sample) if n==j) for j in [control,ij]]
                stats.append(dict(gpu=rank+3,phase=phase,group=group,layers=len(seq),dn=ij[0],up=ij[1],trial=trial,baseline=a,test=b,saved=a-b,bitdiff=0))
                saves[ij].append(a-b)
        best=sorted(options,key=lambda k:st.median(saves[k]),reverse=True)
        print(rank,phase,group,[(ij,round(st.median(saves[ij]),3),sum(x>0 for x in saves[ij])) for ij in best[:5]],flush=True)
        return best
    for name in ['down','up']:
        tour(rows[::4],name,[(j,-1) for j in range(16)] if name=='down' else [(-1,j) for j in range(8)],9,0)
    # Choose the merged shortlist from both cards in a second independent run.
    f=home/'selection.json'
    if f.exists():
        opts=json.loads(f.read_text())
        options=[(d,u) for d in opts['down']+[-1] for u in opts['up']+[-1] if (d,u)!=(-1,-1)]
        for t in range(3):tour(rows[t::3],'full',options,17,t+1)
    with open(home/f'{sys.argv[1]}-{rank}.csv','w') as stream1:
        out=csv.DictWriter(stream1,fieldnames=stats[0]);out.writeheader();out.writerows(stats)
if __name__=='__main__':
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==2 and (Path(os.environ['er3'])/'STOP').exists()
    for rank in [0,1]:
        with torch.cuda.device(rank),torch.cuda.stream(torch.cuda.Stream(device=rank)):one(rank)
    if sys.argv[1]=='first':
        raw=[list(csv.DictReader((home/f'first-{g}.csv').open())) for g in [0,1]]
        options={}
        for name,k,n in [('down','dn',16),('up','up',8)]:
            def saved(i):
                return min(st.median(float(x['saved']) for x in a if x['phase']==name and int(x[k])==i) for a in raw)
            options[name]=sorted([i for i in range(n) if saved(i)>.75],key=saved,reverse=True)[:3]
        print('SELECTION',options,flush=True)
        (home/'selection.json').write_text(json.dumps(options))
