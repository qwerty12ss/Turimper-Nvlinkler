from pathlib import Path
import re
def policy(v):
    v=v.removesuffix('_meter')
    if v=='base':return 0
    m=re.match('p([0-9]+)(?:_|$)',v)
    if m:return int(m[1])
    raise ValueError(v)
def activate(E,v,z):
    if not E.name.startswith('tp2-H12-'):return
    arm=policy(v)
    p=E/'policy12'
    assert p.is_file() and 0<=arm<=371 and arm%100<=71
    if arm>=100:assert 'H12 lex' in (E/'d7.py').read_text()
    tmp=p.with_suffix('.tmp')
    tmp.write_text(str(arm)+'\n');tmp.replace(p)
def check(log,v):
    match=policy(v)
    assert all(f'H12 tree {match} rank {r} ' in log for r in (0,1)),v
    if match%100>=48:assert all(f'H12 prefix history {match} rank {r} count 512' in log for r in (0,1)),v
    if match>=100 or 'H12 lex ' in log:
        expected=[0,1,2] if match//100==3 else [match//100]
        assert sum(all(f'H12 lex {match} rank {r} base {match%100} requested {match//100} active {n}' in log for r in (0,1)) for n in expected)==1,v
