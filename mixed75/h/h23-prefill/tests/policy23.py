from pathlib import Path
import sys,types
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import policy20
s=types.SimpleNamespace
routes=sys.modules['k7_routes']=s()
ref=object()
p=sys.modules['pp17']=s(_scan=ref,_mode=3,_bind=lambda *a:object())
def before(cfg,rank):
    calls.append(cfg['pp20'])
    e.hook=lambda:calls.append('done')
e=s(begin=before,ROOT=Path('.'))
policy20.enable(e)
for n in [0,1,1280,1792,2048,2304,4607,4608,131072,262144,524288]:
 for mode in [18171,*range(23001,23008)]:
    calls=[]
    routes.remaining=n
    e.begin(dict(pp20=mode),0)
    bits=mode-23000 if mode!=18171 and n>=4608 else 0
    expected=(1787 if n>=4608 else 9979 if n in [1792,2048] else 0)+(32768 if bits&1 else 0)+(2048 if bits&2 else 0)
    assert calls==[expected] and (p._scan is not ref)==bool(bits&4)
    e.hook()
    assert p._scan is ref and calls[-1]=='done'
print('88 routes PASS')
