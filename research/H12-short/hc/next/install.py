from pathlib import Path
import csv,statistics,sys,os,re,shutil
src=Path(__file__).parent.resolve()
dst=Path(sys.argv[1]).resolve()
assert dst.parent==Path(os.environ['p']) and (dst/'STOP').exists() and re.fullmatch('tp2-H12-round[5-9]-engine-1216',dst.name)
rows=[r for g in [0,1] for r in csv.DictReader(open(src/f'verify-{g}.csv')) if r['phase']=='full' and r['dn']=='28' and r['up']=='14']
assert len(rows)==102 and all(int(x['bitdiff'])==0 and float(x['saved'])>0 for x in rows)
f=dst/'hcfast.py'
assert f.resolve()==f and f.stat().st_nlink==1 and f.read_bytes()==(Path(os.environ['er4'])/'hcfast.py').read_bytes()
s=f.read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('HC_DOWN,HC_UP=(10, 7)','HC_DOWN,HC_UP=(28, 14)')
replace("'hcx.so'","'hcnext.so'")
replace("'hcx13.so'","'hcchannel.so'")
replace("new12.finish12.argtypes=[P,P,P,I,I,P]","fast.finishx.argtypes=[P,P,P,I,I,P]")
replace("check(new12.finish12(","check(fast.finishx(")
replace("'H12 HC finish 2'","'H12 HC packed lowrank next 28 14'")
replace('        y,gate,prob=up(low,w,xn,UP,True)','''        transformed=low.view(8,8,4,4,2).permute(1,0,3,2,4).contiguous().view_as(low)
        y,gate,prob=up(transformed,w,xn,UP,True)''')
compile(s,str(f),'exec')
if '--dry-run' not in sys.argv:
    for old,name in [('alt.so','hcnext.so'),('channel.so','hcchannel.so')]:
        assert not (dst/name).exists()
        shutil.copyfile(src/old,dst/name)
    f.write_text(s)
    print('HC 28/14 installed')
