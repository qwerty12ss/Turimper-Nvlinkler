"""Reproduce the local clients from frozen H15 and QSA-exact sources."""
from pathlib import Path
import ast
d=Path(__file__).resolve().parent
s=d.parents[1]/'H15-audit'
src=(d.parents[1]/'QSA-exact-1216/lab/collect.py').read_text()
def replace(a,b):
 global src
 assert src.count(a)==1,(a,src.count(a))
 src=src.replace(a,b)
def save(p):
 ast.parse(src)
 (d/p).write_text(src)
src=src.replace('18793','18807').replace('tp2-qexact-1216','tp2-qnv-1217')
replace('trace_aux=(kind in ("live1trace","live2trace"))','trace_aux=kind.endswith("trace")')
replace(next(l for l in src.splitlines() if "if kind.startswith('live'):search=" in l),"""    assert re.fullmatch('p[BSbsUV](audit|trace|timers)?',kind)
    search=kind[1]""")
replace(next(l for l in src.splitlines() if "assert re.findall(r'H14 key " in l),"""            assert re.findall(r'H14 key (\\w)',log)==[kind[1]]*2
            assert row['arm']==[dict(U='B',V='S').get(kind[1],kind[1].upper())]*2,row['arm']""")
replace("            row.update(k=k,phase=kind,", "            row.update(k=k,graph=kind[1],phase=kind,")
replace("            mode,kind,job=desc.split(':')","            assert not (Path(os.environ['T'])/'ABORT').exists()\n            mode,kind,job=desc.split(':')")
src=src.replace("kind in ('profile','timers')","(kind=='profile' or kind.endswith('timers'))")
replace("            log=C.peek(t0)","""            # Log forwarding by the process manager may lag the HTTP response.
            until=time.monotonic()+25
            while True:
                log=C.peek(t0)
                if 'SM75 H finished' in log and (not row.get('cached') or log.count('H15 tail ')>=2):break
                if time.monotonic()>until:break
                time.sleep(.05)
            if row.get('mismatch') is None:row.update(C.verify(t0))""")
save('collect.py')
src=(s/'client15.py').read_text().replace('18759','18807').replace('tp2-H15-audit-1216','tp2-qnv-1217').replace('tp2-audit15.','qnv.').replace("L=Path(__file__).resolve().parent","L=Path(__file__).resolve().parents[1]").replace("L/'trace-path'","L/'root'")
src=src[:src.index("    if arm in ('H14','H15'):")]+"""    assert arm in ('B','S','b','s','V','U')
    graph=arm
    c.update(variant=10,quick=True,duo=True,gdn14='packed',q14='01',hc14=2,repair15=True,tail15=True)
"""+src[src.index('    if audit:c.update('):]
src=src.replace("time.monotonic()+10","time.monotonic()+25")
save('clientnv.py')
src=(s/'six15.py').read_text().split('def compare(k,t):')[0].replace('from client15 import *','from clientnv import *')
replace("R=L/'results'","R=raw/'long'")
replace("    if arm=='H15' and phase!='cold':","    if phase!='cold':")
replace("    assert get(out/'ids.json')==get(L.parent/'H14-accept/results'/f'H14-{k}-{t}-warm'/'ids.json')","""    ref=L.parent/'H15-audit/results'/f'H15-{k}-{t}-warm'
    row['same_ids']=get(out/'ids.json')==get(ref/'ids.json')
    row['same_h14_ids']=get(out/'ids.json')==get(L.parent/'H14-accept/results'/f'H14-{k}-{t}-warm'/'ids.json')
    for field in ('request_sha256','image_sha256','input_sha256','answer_sha256','start_epoch'):
        row[field]=a[field]
    row['ids_sha256']=hashlib.sha256(json.dumps(get(out/'ids.json')).encode()).hexdigest()""")
replace("    assert (out/(t+'.txt')).read_bytes()==","    row['same_text']=(out/(t+'.txt')).read_bytes()==")
save('requests6.py')
