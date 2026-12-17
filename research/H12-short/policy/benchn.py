"""Trace replay, invariants, teacher verification and timing. Run under parent gate only."""
from pathlib import Path
from types import ModuleType
def prefix(path,marker,ctx):
    text=path.read_text()
    assert text.count(marker)==1
    exec(compile(text[:text.index(marker)],str(path),'exec'),ctx)
prefix(Path(__file__).with_name('bench.py'),'def timings(device):',globals())
v2=ModuleType('v2bench')
v2.__file__=str(ROOT/'v2/bench.py')
prefix(Path(v2.__file__),'tasks={k:Task(k).raw',v2.__dict__)
sys.path.insert(0,str(ROOT/'novel'))
import screen_history as sh
candidate=v2.library(ROOT/'novel/tree14.so',True,False)
prior={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'validation.csv'))}
for arm,orig in ((10,3),(11,7),(12,4),(13,1),(14,3),(15,3)):
    v=vector(*labels[methods[orig]])
    v[27:42]=sh.DEFAULT[27:42]
    v[27:30]=[2,.5,.5]
    v[39]=-2 if arm<=13 else -1 if arm==14 else 31
    methods[arm]=methods[orig]+'U'+str(int(v[39]))
    for d in tasks:golden[d.name,methods[arm]]=sh.predict(d,v)
def time14(dev):
    n=128
    b=v2.Buffer(tasks[1].raw[840:840+n],dev)
    graphs={}
    for lib in (v2.ref,candidate):
        v2.boot(lib,3,0,b.s)
        b.run(lib,'both',0,8)
        graphs[lib]=b.graph(lib,'both')
    modes=[(3,-1),(3,0),(3,1),(3,7),(10,0),(10,1),(10,6),(10,7)]
    samples=[];results=[]
    for j in range(13):
        for arm,mode in (modes if j%2==0 else modes[::-1]):
            lib=v2.ref if mode<0 else candidate
            v2.boot(lib,arm,max(0,mode),b.s)
            g=graphs[lib];g.replay()
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record();g.replay();end.record();end.synchronize()
            val=start.elapsed_time(end)*1000/n
            samples.append(dict(gpu=dev.index+3,arm=arm,mode=mode,pair=j,us=val))
    def group(a,z):return [r['us'] for r in samples if r['arm']==a and r['mode']==z]
    old=group(3,-1)
    for arm,mode in modes:
        x=group(arm,mode)
        delta=[a-b for a,b in zip(old,x)]
        results.append(dict(gpu=dev.index+3,arm=arm,mode=mode,us=round(st.median(x),5),save=round(st.median(delta),5),wins=sum(d>0 for d in delta),pairs=len(x)))
    return samples,results
rows=[];raw14=[];times14=[]
for rank in range(2):
    device=torch.device('cuda',rank)
    with torch.cuda.device(device):
        s=torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            for mode in (0,1,7):
                assert candidate.config13(mode)==0
                for arm in (1,3,4,7,10,11,12,13,14,15):
                    group=[dict(validation(d,device,arm),mode=mode) for d in tasks]
                    rows+=group;save('novel/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<10:assert r['tree_hash']==prior[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device)
            ts,ss=time14(device)
            raw14+=ts;times14+=ss
            save('novel/gpu-raw.csv',raw14);save('novel/gpu-times.csv',times14)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY14 PASS',flush=True)
