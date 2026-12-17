"""Install exact 8x8x256 attention only on the stopped experimental SM75 instance."""
from pathlib import Path
import os,json,hashlib,sys,csv,shutil,re
D=Path(__file__).parent.resolve()
ek=Path(os.environ['ek'])
dst=Path(sys.argv[1]).resolve()
assert dst.parent==ek.parent and re.fullmatch('tp2-H12-round[0-9]+-engine-1216',dst.name) and (dst/'STOP').exists()
file=dst/'coop75.py'
assert file.resolve()==file and file.stat().st_nlink==1 and file.read_bytes()==(ek/'coop75.py').read_bytes()
assert (D/'base.sha256').read_text()==hashlib.sha256((Path(os.environ['b'])/'coop75.cu').read_bytes()).hexdigest()
raw=list(csv.DictReader((D/'confirm.csv').open()))
def score(u):
    v=[r for r in raw if int(r['u'])==u]
    if {(int(r['rank']),int(r['seq'])) for r in v} != {(k,j) for k in (0,1) for j in (131072,262144,524288)}:return -1
    if not all(int(r['n'])==29 and int(r['wins'])>=24 for r in v):return -1
    return min(float(r['gain']) for r in v)
opts=json.loads((D/'keep.json').read_text())
win=max(opts,key=score)
assert score(win)>5
print('COOP option',win,'lowest saved us/ten',score(win))
s=file.read_text()
tag='    code=lib.cooperative(ct.byref(args),out.shape[0],torch.cuda.current_stream().cuda_stream)'
assert s.count(tag)==1
s=s.replace('samples = {}','''samples = {}
new12=ct.CDLL(str(Path(__file__).with_name("coop12.so"))).run
new12.argtypes=(ct.POINTER(Args),ct.c_int,ct.c_int,ct.c_void_p)
new12.restype=ct.c_int
checked=False''')
s=s.replace(tag,f'''    global checked
    if k.shape[1]==2304 and out.shape[0]==16 and k.stride(1)%16==0 and k.stride(0)%16==0 and not k.data_ptr()%16 and not v.data_ptr()%16:
        if not checked:
            print("H12 coop {win}",k.stride(),flush=True)
            checked=True
        code=new12(ct.byref(args),16,{win},torch.cuda.current_stream().cuda_stream)
    else:
    '''+tag)
compile(s,str(file),'exec')
if '--dry-run' not in sys.argv:
    assert not (dst/'coop12.so').exists()
    shutil.copyfile(D/'new.so',dst/'coop12.so')
    file.write_text(s)
