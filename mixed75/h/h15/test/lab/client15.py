"""One exclusive private lab process. Never uses the router."""
from pathlib import Path
import os,json,requests,re,sys,time,hashlib
L=Path(__file__).resolve().parent
E=Path.cwd()
assert E.name=='tp2-H15-audit-1216' and E==Path(os.environ['Z'])
sys.path.insert(0,str(E))
from session14 import HEADER,read_key,issue
BASE='http://127.0.0.1:18759'
raw=Path((L/'trace-path').read_text().strip())
assert raw.parent==Path('/dev/shm') and raw.is_dir() and raw.name.startswith('tp2-audit15.')
auth='Bearer '+(E/'state/key').read_text()
key=read_key()
assert key
s=requests.Session()
s.trust_env=False
s.headers['Authorization']=auth
def put(f,v):
    p=E/f
    tmp=p.with_suffix('.h14tmp')
    tmp.write_text(v)
    tmp.replace(p)
def config(tag,arm,k,audit=None):
    assert not (E/'STOP').exists() and (E/'policy12').read_text().strip()=='138'
    assert (E/'draft_mode').read_text().strip()=='3'
    c=dict(mode=2,variant=0,trace=False,verify=False,fast_plan=True,name=tag)
    if arm in ('H14','H15'):
        c.update(variant=10,quick=True,duo=True,gdn14='packed',q14='01',hc14=2)
    else:assert arm=='H13'
    graph=('U' if k<256 else 'V') if arm in ('H14','H15') else ('B' if k<256 else 'S')
    if arm=='H15':
        c.update(repair15=True,tail15=True)
    if audit:c.update(audit=str(audit))
    put('mode13',json.dumps(c))
    put('active7.json',json.dumps(dict(mode='L',meter=False,audit=bool(audit),path=str(audit or raw))))
    put('which6',graph)
    put('job',tag)
    return (E/'engine.log').stat().st_size,graph
def logs(pos,graph):
    until=time.monotonic()+10
    while True:
        with (E/'engine.log').open('rb') as f:
            f.seek(pos)
            lines=f.read().decode(errors='replace')
        if 'SM75 H finished' in lines:break
        assert time.monotonic()<until,'missing finish event'
        time.sleep(.1)
    assert 'mismatch 0' in lines and re.findall(r'H14 key (\w)',lines)==[graph,graph]
    enc=re.findall(r'H14 encoder (\d+) (\d+) ([\d.]+)',lines)
    assert len(enc)==1,len(enc)
    e,h,t=enc[0]
    return dict(repair=lines.count("H15 repair"),tail=re.findall(r'H15 tail (\d+) (\d+) (\d+) (\d+) (\d+) order (\w+)',lines),
        enabled=int(e),hit=int(h),encoder_ms=float(t),quick=lines.count('H14 quick'),graph=graph,
        gdn=[int(n) for n in re.findall(r'H14 producer [01] packed (\d+)',lines)],
        hc=[int(n) for n in re.findall(r'H14 HC [01] 2 (\d+)',lines)],
        clean=('mismatch 0' in lines and 'Traceback' not in lines),
        policy=lines.count('H12 tree 138 rank'),draft=lines.count('H10 draft stage 3 diag 0'),arm=lines.count('H7 active L'))
