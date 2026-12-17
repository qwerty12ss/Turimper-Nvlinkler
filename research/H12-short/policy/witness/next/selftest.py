"""Independent CPU reconstruction of the new graph fixtures and policy map."""
from input_check import *
import tempfile,subprocess,ast
base=(DIR.parents[1]/'benchp.py').read_text()
exec(base[base.index('bases=['):base.index('for d in tasks:')])
def param(arm):
    v=policy(bases[arm-48]);cfg=choices[settings[arm-48]]
    v[78:78+len(cfg)]=cfg
    return v
def fixture():
    src=Path(DIR/'input.cc').read_text()
    src=src.replace('results[3*t]=accepted;', 'results[3*t]=a[int(opt[94])+1].token;')
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        tmp=Path(tmp);file=tmp/'sample.cc';file.write_text(src)
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-strict-aliasing','-fPIC','-shared',str(file),'-o',str(tmp/'sample.so')],check=True,env=dict(os.environ,TMPDIR=str(tmp)))
        sampler=C.CDLL(str(tmp/'sample.so'))
        sampler.replay.argtypes=core.replay.argtypes;sampler.replay.restype=C.c_int
        def expect(arm,depth,example,picked):
            v=param(arm);v[94]=depth
            r=np.zeros((1,2169),np.int32)
            r[0,:112]=np.arange(100,212)
            r[0,2168]=1
            for k in range(depth):
                r[0,112:1904].view(np.float32)[k*256]=12
                r[0,1904:2016].view(np.float32)[k*16]=12
            gold=np.zeros((1,7),dtype=np.int32);buf=np.empty((1,3),np.int32)
            for history,target in [([],100+16*depth),(example,picked)]:
                ids=np.asarray(history[-512:],dtype=np.int32)
                assert not sampler.replay(1,r.ctypes.data,gold.ctypes.data,fit.ctypes.data,v.ctypes.data,buf.ctypes.data,None,None,ids.ctypes.data,len(ids))
                assert buf[0,0]==target,(arm,depth,len(history),target,buf[0,0])
        for line in base.splitlines():
            if line.strip().startswith('expect('):exec(line.strip(),{'expect':expect})
    print('CPU fixtures passed')
def controls():
    checks={}
    for root in ('recent','shift',''):
        for r in csv.DictReader(open(DIR.parent/root/'gpu-validation.csv')):
            checks[int(r['arm']),r['task']]=int(r['accepted'])
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=task(name)
        for arm in (3,24,26,30,40,46,*range(48,64)):
            if arm<48:
                b=predict(d,policy(arm))
                assert int(b[d.valid].sum())==checks[arm,name],(arm,name)
            else:
                b=feed(d,param(arm))
                ref=bases[arm-48]
                rows.append(dict(arm=arm,task=name,ref=ref,n=int(d.valid.sum()),score=int(b[d.valid].sum()),net=int(b[d.valid].sum())-checks[ref,name]))
    save('witness/next/expect.csv',rows)
    for arm in range(48,64):
        group=[r for r in rows if r['arm']==arm]
        print(arm,group[0]['ref'],sum(r['score'] for r in group),sum(r['net'] for r in group),sum(r['net'] for r in group[-2:]))
if __name__=='__main__':fixture();controls()
