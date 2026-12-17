from pathlib import Path
import csv,sys,os,re,statistics as st,shutil
home=Path(__file__).parent.resolve()
dst=Path(sys.argv[1]).resolve()
assert dst.parent==Path(os.environ['p']) and (dst/'STOP').exists() and re.fullmatch('tp2-H12-round[4-9][0-9]?-engine-1216',dst.name)
rows=[r for g in [0,1] for r in csv.DictReader((home/f'verify-{g}.csv').open()) if r['phase']=='full']
opts={(int(r['dn']),int(r['up'])) for r in rows}
def score(opt):
    a,b=opt
    pairs=[]
    for group in range(1,4):
        for gpu in [3,4]:
            z=[float(r['saved']) for r in rows if int(r['dn'])==a and int(r['up'])==b and int(r['gpu'])==gpu and int(r['group'])==group and int(r['bitdiff'])==0]
            if len(z)!=17 or sum(i>0 for i in z)<14:return -1
            pairs.append(st.median(z))
    return min(pairs)
win=max(opts,key=score)
print('HC packet winner',win,'lowest saved us/27 layers',score(win))
assert score(win)>5
f=dst/'hcfast.py'
assert f.resolve()==f and f.stat().st_nlink==1 and f.read_bytes()==(Path(os.environ['er3'])/'hcfast.py').read_bytes()
s=f.read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('def ptr(x):',f'''HC_DOWN,HC_UP={win}
fast=C.CDLL(str(Path(__file__).with_name('hcx.so')))
fast.runup.argtypes=lib.runup.argtypes
fast.rundn.argtypes=lib.rundn.argtypes
codec=C.CDLL(str(Path(__file__).with_name('hcx13.so'))).p13codec
codec.argtypes=[I,P,P,I,I,P,P]
def ptr(x):''')
sub('    check(lib.runup(ptr(x),ptr(w),ptr(xn),ptr(y),ptr(gate),ptr(prob),v,stream()))','''    target,mode=(fast,HC_UP) if HC_UP>=0 else (lib,v)
    check(target.runup(ptr(x),ptr(w),ptr(xn),ptr(y),ptr(gate),ptr(prob),mode,stream()))''')
sub('    check(lib.rundn(ptr(x),ptr(w),ptr(z),n,v,count,stream()))','''    target,mode=(fast,HC_DOWN) if HC_DOWN>=0 else (lib,v)
    check(target.rundn(ptr(x),ptr(w),ptr(z),n,mode,count,stream()))''')
sub('def layout(want_packed):','''    # Validate each loaded weight before the first in-place change.
    invalid=weights[0].new_zeros((1,),dtype=torch.int32)
    count=0
    for w in weights:
        if not xeligible(w):continue
        n,k=w.shape
        z=xpack(w,invalid)
        restored=w.new_empty(w.shape)
        check(codec(1,ptr(z),ptr(restored),n,k,None,stream()))
        invalid.add_((w.view(torch.int16)!=restored.view(torch.int16)).any().to(torch.int32))
        count+=1
    if invalid.item()!=0:raise ValueError("HC13 weights outside reversible domain")
    print("H12 HC13 exact live roundtrip",HC_DOWN,HC_UP,count,flush=True)
def xeligible(w):
    return (HC_DOWN if w.shape[1]==8192 else HC_UP)>=0
def xpack(w,invalid):
    n,k=w.shape
    z=w.new_empty((n,k*13//16))
    check(codec(0,ptr(w),ptr(z),n,k,ptr(invalid),stream()))
    return z
def xunpack(w):
    if not xeligible(w):return unpack(w)
    z=torch.empty_like(w)
    n,k=w.shape
    check(codec(1,ptr(w),ptr(z),n,k,None,stream()))
    return z
def layout(want_packed):''')
sub('    fn=pack if want_packed else unpack','''    invalid=weights[0].new_zeros((1,),dtype=torch.int32) if want_packed else None
    fn=pack if want_packed else unpack''')
sub('        if UP//2==3 and w.shape[1]==256:', '''        if xeligible(w):
            if want_packed:
                z=xpack(w,invalid)
                w.view(-1)[:z.numel()].copy_(z.view(-1))
            else:w.copy_(xunpack(w))
        elif UP//2==3 and w.shape[1]==256:''')
sub('    packed=want_packed','''    if want_packed and invalid.item():raise RuntimeError("HC13 re-pack failed")
    packed=want_packed''')
sub('unpack(dlayer(m).weight)','xunpack(dlayer(m).weight)')
sub('(unpack4 if UP>=6 else unpack)','(unpack4 if UP>=6 else xunpack)')
compile(s,str(f),'exec')
if '--dry-run' not in sys.argv:
    for old,name in [(home/'hcx.so','hcx.so'),(home.parents[1]/'draftmath/p13/libp13.so','hcx13.so')]:
        assert not (dst/name).exists()
        shutil.copyfile(old,dst/name)
    f.write_text(s)
