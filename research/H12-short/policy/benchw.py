"""Verify old-arm stability, previous-window causality and actual cost under the lab gate."""
from pathlib import Path
src=Path(__file__).with_name('benchg.py')
pre=src.read_text().split('def time15(dev):')[0]
exec(compile(pre,str(src),'exec'),globals())
wi=ModuleType('witnessfit')
wi.__file__=str(ROOT/'witness/test.py')
prefix(Path(wi.__file__),'def score(train,base,label,opt):',wi.__dict__)
for arm in range(22,30):
    v=(wi.P10 if arm%2 else wi.P3).copy()
    v[42:]=[1,4 if arm in (24,25) else 6,31 if arm>=28 else 0,0,2 if arm in (26,27) else 0,1]
    methods[arm]='previous'+str(arm)
    for d in tasks:golden[d.name,methods[arm]]=wi.predict(d,v)
v15=candidate
candidate=v2.library(ROOT/'witness/tree16.so',True,False)
prior15={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'gap/gpu-validation.csv'))}
def causal16(dev):
    s=torch.cuda.current_stream(dev).cuda_stream
    lib=configure(22,s)
    dtype=torch.int32
    def i32(x):return torch.tensor(x,device=dev,dtype=dtype)
    old=torch.zeros((8,16),dtype=dtype,device=dev)
    old[:,8]=i32([-1,0,0,1,2,1,2,1])
    old[:,9]=i32([0,1,1,2,2,2,2,2])
    old[:,10]=i32([0,333,334,100,100,101,102,103])
    old[:,12]=i32([2,3,2,0,0,0,0,0])
    old[:,13]=i32([0,0,1,0,0,1,1,2])
    old[:,1]=i32([0,1,2,1,2,1,2,1]);old[3:,2]=i32([3,4,5,6,7])
    tokens=old[:,10].contiguous()
    target=i32([211,201,202,117,118,190,191,192])
    ids=torch.arange(100,212,dtype=dtype,device=dev)
    x=torch.zeros(1792,dtype=torch.float32,device=dev);x[0]=12
    tree=torch.zeros_like(old)
    packed=torch.zeros(8,dtype=dtype,device=dev)
    payload=torch.zeros(17,dtype=dtype,device=dev)
    stats=torch.zeros(20,dtype=dtype,device=dev)
    p=payload.data_ptr()
    def walk():
        assert not lib.walk_tree(old.data_ptr(),target.data_ptr(),tokens.data_ptr(),p,p+32,p+64,stats.data_ptr(),s)
        assert payload[16].item()==1 and payload[8].item()==211
    def build():
        assert not lib.propose_tree(tree.data_ptr(),ids.data_ptr(),x.data_ptr(),x.data_ptr(),packed[1:].data_ptr(),s)
        assert packed[1].item()==100
        return packed[2].item()
    assert build()==116
    walk();assert build()==117 # same previous token in two old nodes, earliest wins
    target[3]=120;walk();assert build()==120 # only most recent completed window
    assert not lib.reset_policy(s);assert build()==116
    target[3]=117;walk()
    assert not lib.reset_policy(s) # immediately before capture, not inside the repeated graph
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream(dev)):
        assert not lib.propose_tree(tree.data_ptr(),ids.data_ptr(),x.data_ptr(),x.data_ptr(),packed[1:].data_ptr(),s)
    graph.replay();assert packed[2].item()==116
    walk();graph.replay();assert packed[2].item()==117
    assert not lib.reset_policy(s);graph.replay();assert packed[2].item()==116
    print('causal16',dev,'ok',flush=True)
def time16(dev):
    samples=[];results=[]
    for n,first,trials in [(128,840,13),(896,510,7)]:
        b=v2.Buffer(tasks[1].raw[first:first+n],dev)
        graphs={}
        for lib in (v15,candidate):
            v2.boot(lib,3,1,b.s)
            b.run(lib,'both',0,8)
            assert not lib.reset_policy(b.s)
            graphs[lib]=b.graph(lib,'both')
        modes=[-1,3,10,22,23,26]
        for j in range(trials):
            for arm in (modes if j%2==0 else modes[::-1]):
                lib=v15 if arm<0 else candidate
                v2.boot(lib,3 if arm<0 else arm,1,b.s)
                g=graphs[lib];g.replay()
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record();g.replay();end.record();end.synchronize()
                val=start.elapsed_time(end)*1000/n
                samples.append(dict(gpu=dev.index+3,arm=arm,n=n,pair=j,us=val))
        def group(a):return [r['us'] for r in samples if r['arm']==a and r['n']==n]
        old=group(-1)
        for arm in modes:
            x=group(arm)
            delta=[a-b for a,b in zip(old,x)]
            results.append(dict(gpu=dev.index+3,arm=arm,n=n,us=round(st.median(x),5),save=round(st.median(delta),5),wins=sum(d>0 for d in delta),pairs=len(x)))
        del graphs
    return samples,results
rows=[];raw16=[];times16=[]
for rank in range(2):
    device=torch.device('cuda',rank)
    with torch.cuda.device(device):
        s=torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            for mode in (1,0):
                assert candidate.config13(mode)==0
                for arm in (3,10,16,17,22,23,24,25,26,27,28,29):
                    group=[dict(validation(d,device,arm),mode=mode) for d in tasks]
                    rows+=group;save('witness/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<22:assert r['tree_hash']==prior15[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device);causal16(device)
            ts,ss=time16(device)
            raw16+=ts;times16+=ss
            save('witness/gpu-raw.csv',raw16);save('witness/gpu-times.csv',times16)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY16 PASS',flush=True)
