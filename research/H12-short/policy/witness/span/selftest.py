from pathlib import Path
import tempfile,subprocess,sys
DIR20=Path(__file__).parent.resolve()
sys.path.insert(0,str(DIR20.parent/'next'))
from span_cpu import *
from input_check import choices
base=(DIR20.parents[1]/'benchx.py').read_text()
prev=(DIR20.parents[1]/'benchp.py').read_text()
exec(prev[prev.index('bases=['):prev.index('for d in tasks:')])
exec(base[base.index('bases20=['):base.index('variants20=')])
variants20=json.loads((DIR/'span-lock.json').read_text())
def param(arm):
    if arm<48:return policy(arm)
    if arm<64:
        v=policy(bases[arm-48]);cfg=choices[settings[arm-48]]
        v[78:78+len(cfg)]=cfg
        return v
    v=param(bases20[arm-64]);cfg=variants20['natural4' if arm&2 else 'middle4']
    v[87:87+len(cfg)]=cfg
    return v
def fixture():
    src=Path(DIR/'span.cc').read_text()
    src=src.replace('results[3*t]=accepted;', 'results[3*t]=a[1].token;')
    with tempfile.TemporaryDirectory(dir=DIR20) as tmp:
        tmp=Path(tmp);file=tmp/'sample.cc';file.write_text(src)
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-strict-aliasing','-fPIC','-shared',str(file),'-o',str(tmp/'sample.so')],check=True,env=dict(os.environ,TMPDIR=str(tmp)))
        sampler=C.CDLL(str(tmp/'sample.so'))
        sampler.replay.argtypes=core.replay.argtypes;sampler.replay.restype=C.c_int
        def expect(arm,history,first,actual,picked):
            v=param(arm)
            n=1+len(actual)
            r=np.zeros((n,2169),np.int32)
            r[:,:112]=np.arange(100,212)
            r[:,2168]=1
            r[:,2152]=[first,*actual]
            r[:,2160]=[*actual,100]
            r[:,2016+9:2144:16]=1
            r[:,2016+9]=0
            r[:,2016+16+10:2144:16]=np.arange(730,737)
            r[:,2144:2152]=r[:,2160:2161]
            gold=np.zeros((n,7),dtype=np.int32);buf=np.empty((n,3),np.int32)
            ids=np.asarray(history[-512:],dtype=np.int32)
            assert not sampler.replay(n,r.ctypes.data,gold.ctypes.data,fit.ctypes.data,v.ctypes.data,buf.ctypes.data,None,None,ids.ctypes.data,len(ids))
            assert buf[0,0]==100 and buf[-1,0]==picked,(arm,history[:10],picked,buf[:,0])
        for line in base.splitlines():
            if line.strip().startswith('expect('):exec(line.strip(),{'expect':expect})
    print('CPU fixtures passed',sum(line.strip().startswith('expect(') for line in base.splitlines()))
def controls():
    checks={}
    for root in ('recent','shift',''):
        for r in csv.DictReader(open(DIR.parent/root/'gpu-validation.csv')):
            checks[int(r['arm']),r['task']]=int(r['accepted'])
    for r in csv.DictReader(open(DIR/'expect.csv')):checks[int(r['arm']),r['task']]=int(r['score'])
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=task(name)
        for arm in (3,24,40,48,50,52,*range(64,72)):
            b=linked(d,param(arm))
            if arm<64:
                assert int(b[d.valid].sum())==checks[arm,name],(arm,name)
            else:
                ref=bases20[arm-64]
                rows.append(dict(arm=arm,task=name,ref=ref,n=int(d.valid.sum()),score=int(b[d.valid].sum()),net=int(b[d.valid].sum())-checks[ref,name]))
    save('witness/span/expect.csv',rows)
    for arm in range(64,72):
        group=[r for r in rows if r['arm']==arm]
        print(arm,group[0]['ref'],sum(r['score'] for r in group),sum(r['net'] for r in group),sum(r['net'] for r in group[-2:]))
if __name__=='__main__':fixture();controls()
