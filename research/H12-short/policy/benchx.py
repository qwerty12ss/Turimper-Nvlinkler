"""Right-neighbour DFlash forecasts. Run only through the lab owner gate after POLICY19 PASS."""
from pathlib import Path
src=Path(__file__).with_name('benchp.py')
pre=src.read_text().split('def time19(dev):')[0]
exec(compile(pre,str(src),'exec'),globals())
import span_cpu as sc
import json
bases20=[40,24,40,24,50,52,50,52]
variants20=json.loads((ROOT/'witness/next/span-lock.json').read_text())
for arm in range(64,72):
    b=bases20[arm-64]
    if b<48:v=pp.policy(b)
    else:
        v=pp.policy(bases[b-48]);cfg=pp.choices[settings[b-48]]
        v[78:78+len(cfg)]=cfg
    cfg=variants20['natural4' if arm&2 else 'middle4']
    v[87:87+len(cfg)]=cfg
    methods[arm]='span'+str(arm)
    for d in tasks:golden[d.name,methods[arm]]=sc.linked(d,v)
v19=candidate
candidate=v2.library(ROOT/'witness/span/tree20.so',True,False)
candidate.prefill_policy19.argtypes=[P,C.c_int,C.c_int,P]
prior19={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'witness/next/gpu-validation.csv'))}
def causal20(dev,mode):
    stream=torch.cuda.current_stream(dev);s=stream.cuda_stream
    lib=configure(40,s)
    ids=torch.arange(100,212,dtype=torch.int32,device=dev)
    x=torch.zeros(1792,dtype=torch.float32,device=dev)
    tree=torch.zeros((8,16),dtype=torch.int32,device=dev)
    blank=torch.zeros_like(tree)
    blank[0,8]=-1
    blank[0,12]=7
    blank[1:,1]=torch.arange(1,8,dtype=torch.int32,device=dev)
    blank[1:,9]=1
    blank[1:,10]=torch.arange(730,737,dtype=torch.int32,device=dev)
    blank[1:,11]=blank[1:,13]=torch.arange(0,7,dtype=torch.int32,device=dev)
    words=blank[:,10].contiguous()
    teacher=torch.zeros(8,dtype=torch.int32,device=dev)
    packed=torch.zeros(8,dtype=torch.int32,device=dev)
    payload=torch.zeros(17,dtype=torch.int32,device=dev)
    stats=torch.zeros(20,dtype=torch.int32,device=dev)
    assert lib.config12(72)!=0
    assert lib.prefill_policy19(None,0,72,s)!=0
    assert not lib.reset_policy(s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):
        assert not lib.propose_tree(tree.data_ptr(),ids.data_ptr(),x.data_ptr(),x.data_ptr(),packed[1:].data_ptr(),s)
    p=payload.data_ptr()
    def commit(initial,sequence):
        for value in sequence:
            words[0]=initial;teacher.fill_(value)
            assert not lib.walk_tree(blank.data_ptr(),teacher.data_ptr(),words.data_ptr(),p,p+32,p+64,stats.data_ptr(),s)
            assert payload[16].item()==1 and payload[8].item()==value
            initial=value
    def expect(arm,history,first,actual,picked):
        v2.boot(lib,arm,mode,s)
        seed19(arm,s,history)
        g.replay()
        assert packed[1].item()==100,(arm,'first')
        commit(first,actual)
        g.replay()
        assert packed[1].item()==picked,(arm,'active',packed[1].item(),picked)
        packed[0]=actual[-1];teacher.fill_(100)
        assert not lib.walk_tree(tree.data_ptr(),teacher.data_ptr(),packed.data_ptr(),p,p+32,p+64,stats.data_ptr(),s)
        assert payload[8].item()==100
        assert not lib.reset_policy(s)
        commit(880,[510])
        g.replay()
        assert packed[1].item()==100,(arm,'reset')
    expect(64,[510,103,116],880,[510],103)
    expect(65,[510,104,119],880,[510],104)
    expect(66,[510,105,117],880,[510],105)
    expect(67,[510,106,120],880,[510],100)
    expect(64,[510,107,116,510,108,116],880,[510],108)
    expect(64,[510,109,116]+[600]*512,880,[510],100)
    expect(64,[510,110,-1,116],880,[510],100)
    expect(66,[510,730,116,510,111,118],880,[510],111)
    expect(64,[],510,[112,116,510],112)
    expect(66,[],510,[113,116,510],113)
    expect(68,[510,104,116],880,[510],104)
    expect(70,[510,106,116],880,[510],106)
    expect(69,[880,510,114,510,106,116],880,[510],114)
    assert not stats[0].item()
    print('causal20',dev,mode,'ok',flush=True)
def time20(dev):
    samples=[];results=[];fill=[]
    for n,first,trials in [(128,840,13),(896,510,7)]:
        b=v2.Buffer(tasks[1].raw[first:first+n],dev)
        graphs={}
        for lib in (v19,candidate):
            v2.boot(lib,40,1,b.s)
            b.run(lib,'both',0,8)
            assert not lib.reset_policy(b.s)
            graphs[lib]=b.graph(lib,'both')
        modes=[-1,40,50,52,64,66,68,70]
        for j in range(trials):
            for arm in (modes if j%2==0 else modes[::-1]):
                lib=v19 if arm<0 else candidate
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
                arms=(40,50,64,66,68,70) if mode==0 else (3,24,40,48,50,52,*range(64,72))
                for arm in arms:
                    group=[]
                    for d in tasks:
                        current19=d.prompt
                        group.append(dict(validation(d,device,arm),mode=mode))
                        current19=None
                    rows+=group;save('witness/span/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<64:
                            ref=prior19
                            assert r['tree_hash']==ref[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device);causal16(device);causal17(device);causal18(device);causal19(device);causal20(device,mode)
            ts,ss,ff=time20(device)
            raw19+=ts;times19+=ss;loads19+=ff
            for key,vals in [('raw',raw19),('times',times19),('setup',loads19)]:
                save('witness/span/gpu-'+key+'.csv',vals)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY20 PASS',flush=True)
