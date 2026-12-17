from install import *
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
for s in (None,{'sumchoice':2064},{'sumchoice':14064},{'sumchoice':24128-64}):
    for m in (None,{'mix13':2,'mix2':0},{'mix13':0,'mix2':4},{'mix13':3,'mix2':10}):
        with tempfile.TemporaryDirectory(dir=tmp) as t:
            d=Path(t)
            p=d/FUSED;p.parent.mkdir(parents=True)
            names=(FUSED,'mixwrap.py','mixed.py','libmixed2.so','route75.so')
            for n in names:shutil.copyfile(REF/n,d/n)
            (d/'STOP').touch()
            files=plan(d,s,m)
            commit(d,files,dict(sum=s,mem=m))
            if files:
                for n,b in files.items():assert (d/n).read_bytes()==b
                undo(d)
            for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()
print('16 install / rollback checks passed')
