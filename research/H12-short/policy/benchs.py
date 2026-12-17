"""One- and two-window CPU/GPU equivalence and cost. Parent gate only."""
from pathlib import Path
src=Path(__file__).with_name('benchw.py')
pre=src.read_text().split('def time16(dev):')[0]
exec(compile(pre,str(src),'exec'),globals())
mt=ModuleType('multifit')
mt.__file__=str(ROOT/'witness/multi/train.py')
sys.modules['test']=wi
prefix(Path(mt.__file__),'def evaluate(train,ref,base,configs):',mt.__dict__)
for arm in range(30,40):
    v=(mt.P23 if arm%2 else mt.P22).copy()
    if arm in (32,33):v[48:54]=[1,2,0,0,1,1]
    if arm in (34,35):v[46]=2
    if arm>=36:v[56:62]=[2,int(arm<38),6,6,3,0]
    methods[arm]='shift'+str(arm)
    for d in tasks:golden[d.name,methods[arm]]=mt.predict(d,v)
v16=candidate
candidate=v2.library(ROOT/'witness/shift/tree17.so',True,False)
prior16={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'witness/gpu-validation.csv'))}
def causal17(dev):
    s=torch.cuda.current_stream(dev).cuda_stream
    lib=configure(30,s)
    dtype=torch.int32
    old=torch.zeros((8,16),dtype=dtype,device=dev)
    seq=torch.arange(8,dtype=dtype,device=dev)
    old[:,8]=seq-1;old[:,9]=seq;old[:,12]=1;old[7,12]=0
    for i in range(8):old[i,:i+1]=seq[:i+1]
    ids=torch.arange(100,212,dtype=dtype,device=dev)
    x=torch.zeros(1792,dtype=torch.float32,device=dev);x[0]=12
    tree=torch.zeros_like(old)
    packed=torch.zeros(8,dtype=dtype,device=dev)
    payload=torch.zeros(17,dtype=dtype,device=dev)
    stats=torch.zeros(20,dtype=dtype,device=dev)
    tokens=(seq+330).contiguous()
    target=(seq+220).contiguous()
    p=payload.data_ptr()
    def walk(depth,which):
        tokens.copy_(seq+330);target.copy_(seq+220)
        target[0]=211
        if depth:
            tokens[depth]=100;target[depth]=which
        old[:,10]=tokens
        assert not lib.walk_tree(old.data_ptr(),target.data_ptr(),tokens.data_ptr(),p,p+32,p+64,stats.data_ptr(),s)
        assert payload[16].item()==1 and payload[8].item()==211
    assert not lib.reset_policy(s)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream(dev)):
        assert not lib.propose_tree(tree.data_ptr(),ids.data_ptr(),x.data_ptr(),x.data_ptr(),packed[1:].data_ptr(),s)
    def expect(arm,history,check):
        configure(arm,s)
        graph.replay();assert packed[2].item()==116
        for depth,which in history:walk(depth,which)
        graph.replay()
        assert packed[1].item()==100
        assert packed[2].item()==check,(arm,history,check,packed[2].item())
        assert not lib.reset_policy(s);graph.replay();assert packed[2].item()==116
    expect(30,[(1,117)],117)
    expect(30,[(6,119)],119)
    expect(32,[(1,117)],117)
    expect(32,[(6,119)],116)
    expect(30,[(3,120),(0,0)],116)
    expect(36,[(3,120),(0,0)],120)
    expect(36,[(3,120),(1,117)],120)
    expect(38,[(3,120),(1,117)],117)
    expect(37,[(3,120),(0,0),(0,0)],116)
    assert not stats[0].item()
    print('causal17',dev,'ok',flush=True)
def time17(dev):
    samples=[];results=[]
    for n,first,trials in [(128,840,13),(896,510,7)]:
        b=v2.Buffer(tasks[1].raw[first:first+n],dev)
        graphs={}
        for lib in (v16,candidate):
            v2.boot(lib,3,1,b.s)
            b.run(lib,'both',0,8)
            assert not lib.reset_policy(b.s)
            graphs[lib]=b.graph(lib,'both')
        modes=[-1,3,22,23,30,31,32,36,38]
        for j in range(trials):
            for arm in (modes if j%2==0 else modes[::-1]):
                lib=v16 if arm<0 else candidate
                v2.boot(lib,22 if arm<0 else arm,1,b.s)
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
                for arm in (3,22,23,26,30,31,32,33,34,35,36,37,38,39):
                    group=[dict(validation(d,device,arm),mode=mode) for d in tasks]
                    rows+=group;save('witness/shift/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<30:assert r['tree_hash']==prior16[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device);causal16(device);causal17(device)
            ts,ss=time17(device)
            raw16+=ts;times16+=ss
            save('witness/shift/gpu-raw.csv',raw16);save('witness/shift/gpu-times.csv',times16)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY17 PASS',flush=True)
