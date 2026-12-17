from stage3_install import *
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
modes=dict(top=138,joint=838,out=[12,122128],rate=111)
for bits in range(8,12):
    signals={k:v for i,(k,v) in enumerate(modes.items()) if bits&(1<<i)}
    s=candidate('sum','auto');m=candidate('mem','auto')
    with tempfile.TemporaryDirectory(dir=tmp) as t:
        d=Path(t)
        names=(FUSED,'mixwrap.py','mixed.py','libmixed2.so','route75.so',CHOICE,RUN,TOP,SITE+'select7_exact.so')
        for n in names:
            (d/n).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(REF/n,d/n)
        (d/'STOP').touch()
        files=plan(d,s,m);commit(d,files,dict(sum=s,mem=m))
        news=generate(d,signals)
        apply(d,news,signals)
        for n,b in news.items():assert (d/n).read_bytes()==b
        key=pick();delta=prepare(d,key);save(d,delta,key)
        for n,b in delta.items():assert (d/n).read_bytes()==b
        for mm,w,g in [(100,20245,0),(100,4,0),(100,6,21600),(1040010,6,0),(100,1040010,0),(1040010,1040010,0)]:
            info=dict(name='cpu',merged=mm,mix13=111,mix2=w,grouped=g,sumchoice=22128)
            change=prepared(d,info);save3(d,change,info)
            for n,b in change.items():assert (d/n).read_bytes()==b
            undo3(d)
            for n,b in delta.items():assert (d/n).read_bytes()==b
        rollback(d)
        restore(d)
        for n,b in files.items():assert (d/n).read_bytes()==b
        undo(d)
        for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()
print('24 selection upgrades and rollback checks passed')
