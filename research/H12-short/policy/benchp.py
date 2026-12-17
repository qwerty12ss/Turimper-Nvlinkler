"""Per-request prefill dictionary. Only the server owner's isolated gate may run this."""
from pathlib import Path
src=Path(__file__).with_name('benchr.py')
pre=src.read_text().split('def time18(dev):')[0]
exec(compile(pre,str(src),'exec'),globals())
sys.path.insert(0,str(ROOT/'witness/next'))
import input_check as pp
bases=[40,24,40,24,40,24,30,30,46,46,40,24,26,26,3,3]
settings=['main','main','even','even','prefer','prefer','even','prefer','even','prefer','weak','weak','even','prefer','even','prefer']
for d in tasks:
    d.prompt=pp.input_tokens(d.name)
    print('validated input',d.name,len(d.prompt),flush=True)
for arm in range(48,64):
    v=pp.policy(bases[arm-48])
    opts=pp.choices[settings[arm-48]]
    v[78:78+len(opts)]=opts
    methods[arm]='prefill'+str(arm)
    for d in tasks:golden[d.name,methods[arm]]=pp.feed(d,v)
v18=candidate
candidate=v2.library(ROOT/'witness/next/tree19.so',True,False)
candidate.prefill_policy19.argtypes=[P,C.c_int,C.c_int,P]
prior18={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'witness/recent/gpu-validation.csv'))}
def seed19(arm,s,tail):
    tail=np.ascontiguousarray(tail[-512:],dtype=np.int32)
    assert not candidate.prefill_policy19(tail.ctypes.data,len(tail),arm,s)
original19=configure
current19=None
def configure(arm,s):
    lib=original19(arm,s)
    if arm>=48:
        assert current19 is not None
        seed19(arm,s,current19)
    return lib
def causal19(dev):
    stream=torch.cuda.current_stream(dev);s=stream.cuda_stream
    lib=configure(40,s)
    ids=torch.arange(100,212,dtype=torch.int32,device=dev)
    x=torch.zeros(1792,dtype=torch.float32,device=dev)
    u=torch.zeros(112,dtype=torch.float32,device=dev)
    tree=torch.zeros((8,16),dtype=torch.int32,device=dev)
    packed=torch.zeros(8,dtype=torch.int32,device=dev)
    stats=torch.zeros(20,dtype=torch.int32,device=dev)
    payload=torch.zeros(17,dtype=torch.int32,device=dev)
    assert lib.prefill_policy19(None,513,48,s)!=0
    assert lib.prefill_policy19(None,1,48,s)!=0
    assert not lib.reset_policy(s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):
        assert not lib.propose_tree(tree.data_ptr(),ids.data_ptr(),x.data_ptr(),u.data_ptr(),packed[1:].data_ptr(),s)
    def expect(arm,depth,example,picked):
        x.zero_();u.zero_()
        for k in range(depth):x[k*256]=12;u[k*16]=12
        v2.boot(lib,arm,1,s)
        g.replay()
        natural=100+depth*16
        assert packed[depth+1].item()==natural,(arm,depth,'empty')
        seed19(arm,s,example)
        g.replay()
        assert packed[depth+1].item()==picked,(arm,depth,'active',packed[depth+1].item(),picked)
        # Verify that a disagreeing teacher always wins even when the input hypothesis was strong.
        teacher=100+16*tree[:,9].contiguous()
        assert teacher.dtype==torch.int32
        p=payload.data_ptr()
        assert not lib.walk_tree(tree.data_ptr(),teacher.data_ptr(),packed.data_ptr(),p,p+32,p+64,stats.data_ptr(),s)
        assert payload[16].item()>depth and payload[8+depth].item()==natural
        assert not lib.reset_policy(s)
        g.replay()
        assert packed[depth+1].item()==natural,(arm,depth,'reset')
    expect(48,2,[100,116,137],137)
    expect(50,2,[100,116,139],139)
    expect(50,2,[100,116,137,100,116,139],132)
    expect(50,2,[100,-1,116,137],132)
    expect(52,2,[100,116,141],141)
    expect(50,2,[100,116,137]+[500]*512,132)
    expect(50,3,[100,116,132,151,116,132,152],148)
    expect(48,3,[100,116,132,151,116,132,152],151)
    expect(50,4,[100,116,132,148,247000],247000)
    assert not stats[0].item()
    print('causal19',dev,'ok',flush=True)
def time19(dev):
    samples=[];results=[];fill=[]
    for n,first,trials in [(128,840,13),(896,510,7)]:
        b=v2.Buffer(tasks[1].raw[first:first+n],dev)
        graphs={}
        for lib in (v18,candidate):
            v2.boot(lib,40,1,b.s)
            b.run(lib,'both',0,8)
            assert not lib.reset_policy(b.s)
            graphs[lib]=b.graph(lib,'both')
        modes=[-1,24,40,48,50,52,53]
        for j in range(trials):
            for arm in (modes if j%2==0 else modes[::-1]):
                lib=v18 if arm<0 else candidate
                v2.boot(lib,40 if arm<0 else arm,1,b.s)
                if arm>=48:
                    b.stream.synchronize()
                    tick=time.perf_counter_ns()
                    seed19(arm,b.s,tasks[1].prompt)
                    fill.append(dict(gpu=dev.index+3,arm=arm,n=n,pair=j,us=(time.perf_counter_ns()-tick)/1e3))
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
            load=[r['us'] for r in fill if r['arm']==arm and r['n']==n]
            results.append(dict(gpu=dev.index+3,arm=arm,n=n,us=round(st.median(x),5),save=round(st.median(delta),5),wins=sum(d>0 for d in delta),pairs=len(x),setup_us=round(st.median(load),4) if load else 0))
        del graphs
    return samples,results,fill
rows=[];raw19=[];times19=[];loads19=[]
for rank in range(2):
    device=torch.device('cuda',rank)
    with torch.cuda.device(device):
        s=torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            for mode in (1,0):
                assert candidate.config13(mode)==0
                arms=(24,40,48,50,52,53) if mode==0 else (3,24,26,30,40,46,*range(48,64))
                for arm in arms:
                    group=[]
                    for d in tasks:
                        current19=d.prompt
                        group.append(dict(validation(d,device,arm),mode=mode))
                        current19=None
                    rows+=group;save('witness/next/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<48:
                            ref=prior18 if arm in (30,40,46) else prior16
                            assert r['tree_hash']==ref[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device);causal16(device);causal17(device);causal18(device);causal19(device)
            ts,ss,ff=time19(device)
            raw19+=ts;times19+=ss;loads19+=ff
            for key,vals in [('raw',raw19),('times',times19),('setup',loads19)]:
                save('witness/next/gpu-'+key+'.csv',vals)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY19 PASS',flush=True)
