from upgrade import *
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
modes=dict(top=111,joint=811,out=[12,122128],rate=221)
for bits in range(1,16):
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
        restore(d)
        for n,b in files.items():assert (d/n).read_bytes()==b
        undo(d)
        for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()
print('15 combined upgrades and rollback checks passed')
