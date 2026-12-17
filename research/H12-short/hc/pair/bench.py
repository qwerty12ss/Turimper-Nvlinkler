from pathlib import Path
import os,json,numpy as np,torch,sys,ctypes as C,statistics as st,csv,random
home=Path(__file__).parent.resolve()
sys.path[:0]=[os.environ['er5'],str(home.parents[1]/'draftmath/p13')]
import hcfast as ref

src=Path(os.environ['p'])/'tp2-hc-g-1214'
assert Path(ref.__file__).parent==Path(os.environ['er5'])
lib=C.CDLL(str(home/'pair.so'))
lib.runup.argtypes=ref.lib.runup.argtypes
lib.rundn.argtypes=ref.lib.rundn.argtypes
p=ref.ptr
lib.p13codec.argtypes=ref.codec.argtypes
def pack(w):
    n,k=w.shape
    out=w.new_empty(n,k*13//16)
    bad=w.new_zeros((1,),dtype=torch.int32)
    ref.check(lib.p13codec(0,p(w),p(out),n,k,p(bad),ref.stream()))
    assert not bad.item()
    x=torch.empty_like(w)
    ref.check(lib.p13codec(1,p(out),p(x),n,k,None,ref.stream()))
    equal(x,w)
    return out
modes=json.loads((home/'modes.json').read_text())
lib.finishx.argtypes=[C.c_void_p]*3+[C.c_int,C.c_int,C.c_void_p]
def finish(z,u):
    if u<0 or not modes['up'][u][2]:return ref.finish(z)
    lo=z.new_empty((8,256));inj=z.new_empty((8,4)) if z.shape[-1]>256 else None
    ref.check(lib.finishx(p(z),p(lo),p(inj),z.shape[-1],2,ref.stream()))
    return lo,inj
def unpermute(x,u):
    if u<0 or not modes['up'][u][2]:return x
    return x.view(8,8,4,4,2).permute(1,0,3,2,4).contiguous().view_as(x)
def permw(up,w4,u):
    return w4 if u>=0 and modes['up'][u][0]=='up4' else up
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
        bad=d.new_zeros((1,),dtype=torch.int32)
        oldd,oldu=ref.xpack(d,bad),ref.xpack(u,bad)
        assert not bad.item()
        dp,upk=pack(d),pack(u)
        z=down(x,oldd,-1);lo,inj=ref.finish(z)
        assert torch.isfinite(lo).all()
        ans=up(lo,oldu,x,-1,True)
        for t in range(len(modes['down'])):
            equal(down(x,dp,t),z)
        for t in range(len(modes['up'])):
            l,j=finish(z,t)
            equal(l,lo);equal(inj,j)
            for a,b in zip(ans,up(l,upk,x,t,True)):equal(a,b)
            equal(ans[0],up(l,upk,x,t))
        rows.append((x,dp,upk,oldd,oldu,z))
    print('EXACT',rank,len(rows),'weights and all projection stages',flush=True)
    def step(row,i,k,phase):
        x,dp,upk,oldd,oldu,z=row
        if phase!='up':
            z=down(x,oldd if i<0 else dp,i)
            if phase=='down':return z
        lo,_=finish(z,k)
        return up(lo,oldu if k<0 else upk,x,k)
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
    if True:
        for name in ['down','up']:
            tour(rows[::5],name,[(j,-1) for j in range(len(modes[name]))] if name=='down' else [(-1,j) for j in range(len(modes[name]))],7,0)
    # Choose the merged shortlist from both cards in a second independent run.
    f=home/'selection.json'
    if True:
        opts={}
        for name,k in [('down','dn'),('up','up')]:
            def med(i):return st.median(r['saved'] for r in stats if r['phase']==name and r[k]==i)
            opts[name]=sorted(range(len(modes[name])),key=med,reverse=True)[:3]
        print('SHORT',rank,opts,flush=True)


        options=[(d,u) for d in opts['down'] for u in opts['up'] if (d,u)!=(-1,-1)]
        for t in range(3):tour([row for n,row in enumerate(rows) if n%5 and n%3==t],'full',options,13,t+1)
    with open(home/f'{sys.argv[1]}-{rank}.csv','w') as stream1:
        out=csv.DictWriter(stream1,fieldnames=stats[0]);out.writeheader();out.writerows(stats)
if __name__=='__main__':
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==2 and (Path(os.environ['er5'])/'STOP').exists()
    for rank in [0,1]:
        with torch.cuda.device(rank),torch.cuda.stream(torch.cuda.Stream(device=rank)):one(rank)

    data=[list(csv.DictReader(open(home/f'pair-{i}.csv'))) for i in [0,1]]
    out=[]
    for i in range(len(modes['down'])):
        for j in range(len(modes['up'])):
            subset=[[x for x in r if x['phase']=='full' and int(x['dn'])==i and int(x['up'])==j] for r in data]
            if any(len(r)!=39 for r in subset):continue
            worst=min(sum(float(x['saved'])>0 for x in r) for r in subset)
            gain=min(st.median(81*float(x['saved'])/int(x['layers']) for x in r) for r in subset)
            out.append((round(gain,4),worst,i,j))
    print('PAIR',sorted(out,reverse=True),flush=True)
    (home/'result.json').write_text(json.dumps(sorted(out,reverse=True)))
