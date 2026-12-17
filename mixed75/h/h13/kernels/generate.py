"""Generate R6-compatible additive QSA IDs and a register-bounded W13 test build."""
from pathlib import Path
import hashlib, json
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'H12-short'
BASE=HERE.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H12-round6-engine-1216'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
original={
    'qsa12.so':'4a784a29a57b0804168248e166aa95c71300fc176bec7166c9379bd188be748b',
    'h11qsa.py':'b2556a4a79c8dce8a515d7f8f1e6c7241779629ca735a09364d35d68834e80ef',
    'h12_pairmix.so':'6ecc1d90c5576ceeb8fe6190d85da2fcbf708337c404b17ee63cbd89df509981',
    'mixwrap.py':'8f8f5ea3659d6fbcce4892c02425dfee7005c2210141cfb66ded4b4bec200764',
    'shard.so':'a69d00066d632848a285faaa539b762679293f765346ea526aec469d49cbc8a7',
    'ready.so':'feafa525a7c686472a77a9e0aefa2d7cc1591cb119cb8a4a243584df6f998ab9',
    'libqsa10.so':'600ec684dd0d99494624167ee0bda3060f127475a7b7288f713ad4f6b0b136af',
}
def verify():
    for path,hashcode in original.items():
        assert sha(BASE/path)==hashcode,path
def once(s,x,y):
    assert s.count(x)==1, x
    return s.replace(x,y)
def build():
    verify()
    assert sha(SRC/'qsa/qsa12.cu')=='b368bce170b3c278a101e6ec9ab1a27b9ae88ff74b82f37d1ddc53f409db37e8'
    assert sha(SRC/'kernels/pairmix.cu')=='b974be63a0a9c5e52c6014fe7934f4721ffc65265e826c3f2ba51eb286ab366f'
    q=(SRC/'qsa/qsa12.cu').read_text()
    old=next(t for t in q.splitlines() if t.startswith('case 19:'))
    extra=[]
    for warps,i in ((5,28),(3,29)):
        tile=warps*16
        s=old.replace('case 19:',f'case {i}:').replace(',4,1,1,1,1>',f',{warps},1,1,1,1>').replace('width+63)/64)+2,128',f'width+{tile-1})/{tile})+2,{warps*32}')
        assert s.count(f',{warps},1,1,1,1>')==2 and s.count(f'width+{tile-1})/{tile})+2,{warps*32}')==2
        extra.append(s)
    q=once(q,'default: return -2;', '\n'.join(extra)+'\ndefault: return -2;')
    (HERE/'qsa13.cu').write_text(q)
    m=(SRC/'kernels/pairmix.cu').read_text()
    m=once(m,'__global__ void merge13(', '__global__ void __launch_bounds__(256,4) merge13(')
    (HERE/'bounded.cu').write_text(m)
    dest=HERE/'qsa'
    dest.mkdir(exist_ok=True)
    (HERE/'reg64').mkdir(exist_ok=True)
    f=(BASE/'h11qsa.py').read_text()
    f=once(f,'seen12=set()', '''seen12=set()
# One fixed CUDA graph per mode. Select only on worker startup.
import os as _h13_os
_H13_CODES={4:19,5:28,3:29}
_H13_CFG={m:int(_h13_os.environ.get("H13_QSA_"+m,"4")) for m in "BS"}
if any(w not in _H13_CODES for w in _H13_CFG.values()):
    raise ValueError("H13_QSA_B and H13_QSA_S must be 3, 4 or 5")''')
    f=once(f,'        if r not in seen12:print("H12 QSA 19",r,flush=True);seen12.add(r)', '''        mode='B' if r==-1 else 'S'
        warps=_H13_CFG[mode]
        code=_H13_CODES[warps]
        if r not in seen12:
            print("H13 QSA",mode,"rank",r,"warps",warps,"id",code,flush=True)
            seen12.add(r)''')
    f=once(f,'page,r,order,19)','page,r,order,code)')
    compile(f,'h11qsa.py','exec')
    (dest/'h11qsa.py').write_text(f)
    wm=(BASE/'mixwrap.py').read_text()
    wm=once(wm,"h12_pairmix.paired13.argtypes=",'''import hashlib as _h13_hash
if _h13_hash.sha256(Path(__file__).with_name("h12_pairmix.so").read_bytes()).hexdigest() != "_NEW_HASH_":
    raise RuntimeError("H13 W13 library does not match the offline build")
print("H13 W13 register cap 64, paired13=110001 W2=111182",flush=True)
h12_pairmix.paired13.argtypes=''')
    (HERE/'mixwrap.in').write_text(wm)
if __name__=='__main__':build()
