"""Install DFlash-only candidate index. Run on a stopped copy, never on a service."""
from pathlib import Path
from capture import once,put
import sys
e=Path(sys.argv[1]).resolve(); d=e/'d7.py'
assert e.name.startswith('tp2-H11-') and not d.is_symlink() and d.resolve().is_relative_to(e)
backup=d.with_suffix('.prehead')
if '--undo' in sys.argv:
    assert backup.exists()
    backup.replace(d)
    for n in ('head11.py','libhead11.so'):(e/n).unlink()
    exit()
tile,budget=map(int,sys.argv[2:])
assert not backup.exists() and tile in (1,2,4,8) and budget in (32,64,128)
s=once(d.read_text(),'    if method<0:slim=w.index_select(0,chosen)',f'''    if method<0:slim=w.index_select(0,chosen)
    global h11coarse
    import head11
    h11coarse=head11.Coarse(slim,chosen,{tile},{budget})
    print("H11 DFlash INT8 index",rank,{tile},{budget},flush=True)''')
s=once(s,'        return torch.nn.functional.linear(x,slim)','        return h11coarse.compute(x)')
s=once(s,'    setup10()','''    setup10()
    if updating:
        h11coarse.refresh()
        assert torch.equal(h11coarse.old,chosen)''')
s=once(s,'        tiles10=None\n        if rc:raise RuntimeError(rc)\n        return','''        tiles10=None
        if rc:raise RuntimeError(rc)
        h11coarse.refresh(slots)
        return''')
s=once(s,'    rc=online.online7(','    assert stage10==3, "H11-head only tested with stage 3"\n    rc=online.online7(')
compile(s,str(d),'exec')
for n in ('head11.py','libhead11.so'):
    assert not (e/n).exists()
    (e/n).write_bytes((Path(__file__).parent/n).read_bytes())
put(backup,d.read_text())
put(d,s)

