from pathlib import Path
import json,os,torch
root=Path(__file__).parent
duo=False
count=0
current=None
last=None
def begin(p,b,n,c,r,scheduler):
    global duo,count,current,last,cfg
    cfg=json.loads((root/'mode13').read_text())
    duo=cfg.get('duo',False)
    count=0
    f=root/'active14.py'
    st=f.stat().st_mtime_ns
    if last!=st:
        import types
        current=types.ModuleType('active14')
        current.__file__=str(f)
        exec(compile(f.read_text(),str(f),'exec'),current.__dict__)
        last=st
    current.begin(p,b,n,c,r,scheduler,cfg)
def enter(*a):return current.enter(*a)
def handoff(*a):return current.handoff(*a)
def finish(p,b,rec):
    global duo
    rec['duo14']=count
    print('H14 GDN',p.rank,count,flush=True)
    duo=False
    current.finish(p,b,rec)
