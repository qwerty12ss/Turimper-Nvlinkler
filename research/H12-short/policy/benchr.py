"""Expired rejected-branch hypotheses. CPU, GPU and stream isolation under the parent gate only."""
from pathlib import Path
src=Path(__file__).with_name('benchs.py')
pre=src.read_text().split('def time17(dev):')[0]
exec(compile(pre,str(src),'exec'),globals())
rt=ModuleType('recentfit')
rt.__file__=str(ROOT/'witness/recent/train.py')
prefix(Path(rt.__file__),'def evaluate(train,ref,base,configs):',rt.__dict__)
for arm in range(40,48):
    v=(rt.P23 if arm%2 else rt.P22).copy()
    v[64:71]=[2,1,3,-1,0,0,1.1]
    if arm in (42,43):v[64:71]=[1,1,3,-1,0,0,0]
    if arm in (44,45):v[67]=31
    if arm in (46,47):v[46]=2
    methods[arm]='recent'+str(arm)
    for d in tasks:golden[d.name,methods[arm]]=rt.predict(d,v)
v17=candidate
candidate=v2.library(ROOT/'witness/recent/tree18.so',True,False)
prior17={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'witness/shift/gpu-validation.csv'))}
def causal18(dev):
    s=torch.cuda.current_stream(dev).cuda_stream
    lib=configure(40,s)
    dtype=torch.int32
    def i32(data):return torch.tensor(data,dtype=dtype,device=dev)
    old=torch.zeros((8,16),dtype=dtype,device=dev)
    old[:,8]=i32([-1,0,0,1,2,1,2,1])
    old[:,9]=i32([0,1,1,2,2,2,2,2])
    old[:,12]=i32([2,3,2,0,0,0,0,0])
    old[:,13]=i32([0,0,1,0,0,1,1,2])
    old[:,1]=i32([0,1,2,1,2,1,2,1]);old[3:,2]=i32([3,4,5,6,7])
    ids=torch.arange(100,212,dtype=dtype,device=dev)
    x=torch.zeros(1792,dtype=torch.float32,device=dev);x[0]=12
    tree=torch.zeros_like(old)
    packed=torch.zeros(8,dtype=dtype,device=dev)
    payload=torch.zeros(17,dtype=dtype,device=dev)
    stats=torch.zeros(20,dtype=dtype,device=dev)
    p=payload.data_ptr()
    def walk(case,step):
        first=100 if case==-1 else 333+8*step
        second=100 if case>0 else 334
        tokens=i32([330,first,second,390,391,392,393,394])
        target=i32([first,117 if case==-1 else 211+8*step,case if case>0 else 209,210,212,214,216,218])
        old[:,10]=tokens
        assert not lib.walk_tree(old.data_ptr(),target.data_ptr(),tokens.data_ptr(),p,p+32,p+64,stats.data_ptr(),s)
        assert payload[16].item()==2 and payload[8].item()==first and payload[1].item()==1
    assert not lib.reset_policy(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream(dev)):
        assert not lib.propose_tree(tree.data_ptr(),ids.data_ptr(),x.data_ptr(),x.data_ptr(),packed[1:].data_ptr(),s)
    def expect(arm,history,check):
        configure(arm,s)
        graph.replay();assert packed[2].item()==116
        for step,item in enumerate(history):walk(item,step)
        graph.replay()
        assert packed[1].item()==100
        assert packed[2].item()==check,(arm,history,check,packed[2].item())
        assert not lib.reset_policy(s);graph.replay();assert packed[2].item()==116
    expect(30,[117],116)
    expect(40,[117],117)
    expect(40,[-1],116)
    expect(40,[117,120],120)
    expect(40,[117,0],117)
    expect(40,[117,0,0],116)
    expect(42,[117],117)
    expect(42,[117,0],116)
    expect(44,[117],117)
    expect(46,[117],117)
    assert not stats[0].item()
    print('causal18',dev,'ok',flush=True)
def time18(dev):
    samples=[];results=[]
    for n,first,trials in [(128,840,13),(896,510,7)]:
        b=v2.Buffer(tasks[1].raw[first:first+n],dev)
        graphs={}
        for lib in (v17,candidate):
            v2.boot(lib,3,1,b.s)
            b.run(lib,'both',0,8)
            assert not lib.reset_policy(b.s)
            graphs[lib]=b.graph(lib,'both')
        modes=[-1,30,36,40,41,42,46]
        for j in range(trials):
            for arm in (modes if j%2==0 else modes[::-1]):
                lib=v17 if arm<0 else candidate
                v2.boot(lib,30 if arm<0 else arm,1,b.s)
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
                for arm in (22,30,31,36,38,40,41,42,43,44,45,46,47):
                    group=[dict(validation(d,device,arm),mode=mode) for d in tasks]
                    rows+=group;save('witness/recent/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<40:assert r['tree_hash']==prior17[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device);causal16(device);causal17(device);causal18(device)
            ts,ss=time18(device)
            raw16+=ts;times16+=ss
            save('witness/recent/gpu-raw.csv',raw16);save('witness/recent/gpu-times.csv',times16)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY18 PASS',flush=True)
