"""Conditional maximum experiment. Requires successful POLICY14. Parent gate only."""
from pathlib import Path
src=Path(__file__).with_name('benchn.py')
pre=src.read_text().split('def time14(dev):')[0]
exec(compile(pre,str(src),'exec'),globals())
ga=ModuleType('gapfit')
ga.__file__=str(ROOT/'gap/test.py')
prefix(Path(ga.__file__),'def group(train):',ga.__dict__)
for arm in range(16,22):
    v=(ga.P10 if arm%2 else ga.P3).copy()
    v[42:44]=[3,1]
    v[46]=[.20,.12,.16][(arm-16)//2]
    methods[arm]=('W7EIU-2' if arm%2 else 'W7EI')+'-L'+str(round(v[46]*100))
    for d in tasks:golden[d.name,methods[arm]]=ga.predict(d,v)
v14=candidate
candidate=v2.library(ROOT/'gap/tree15.so',True,False)
prior14={(int(r['gpu']),r['task'],int(r['arm'])):r['tree_hash'] for r in csv.DictReader(open(ROOT/'novel/gpu-validation.csv'))}
def time15(dev):
    n=128
    b=v2.Buffer(tasks[1].raw[840:840+n],dev)
    graphs={}
    for lib in (v14,candidate):
        v2.boot(lib,3,0,b.s)
        b.run(lib,'both',0,8)
        graphs[lib]=b.graph(lib,'both')
    modes=[(3,-1),(3,0),(3,7),(10,7),(16,0),(16,7),(17,0),(17,7),(3,1),(10,1),(16,1),(17,1)]
    samples=[];results=[]
    for j in range(13):
        for arm,mode in (modes if j%2==0 else modes[::-1]):
            lib=v14 if mode<0 else candidate
            v2.boot(lib,arm,1 if mode<0 else mode,b.s)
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
rows=[];raw15=[];times15=[]
for rank in range(2):
    device=torch.device('cuda',rank)
    with torch.cuda.device(device):
        s=torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            for mode in (0,1,7):
                assert candidate.config13(mode)==0
                for arm in (3,10,16,17,18,19,20,21):
                    group=[dict(validation(d,device,arm),mode=mode) for d in tasks]
                    rows+=group;save('gap/gpu-validation.csv',rows)
                    print('valid',rank,arm,mode,'net',sum(r['accepted'] for r in group),'mismatch',sum(r['mismatch'] for r in group),flush=True)
                    for r in group:
                        if arm<16:assert r['tree_hash']==prior14[rank+3,r['task'],arm],r
                        assert len({z['tree_hash'] for z in rows if z['task']==r['task'] and z['arm']==arm})==1,r
                stress(device)
            ts,ss=time15(device)
            raw15+=ts;times15+=ss
            save('gap/gpu-raw.csv',raw15);save('gap/gpu-times.csv',times15)
            for x in ss:print('time',x,flush=True)
        s.synchronize()
assert not sum(r['mismatch'] for r in rows)
print('POLICY15 PASS',flush=True)
