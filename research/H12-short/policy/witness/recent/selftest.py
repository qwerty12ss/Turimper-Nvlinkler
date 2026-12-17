"""CPU-only check that the synthetic graph fixtures have the intended first two proposals."""
from pathlib import Path
import tempfile,subprocess,os
from train import *
def parameter(arm):
    v=(P23 if arm%2 else P22).copy()
    if arm in (32,33):v[48:54]=[1,2,0,0,1,1]
    if arm in (34,35):v[46]=2
    if 36<=arm<=39:v[56:62]=[2,int(arm<38),6,6,3,0]
    if 40<=arm<=47:
        v[64:71]=[2,1,3,-1,0,0,1.1]
        if arm in (42,43):v[64:71]=[1,1,3,-1,0,0,0]
        if arm in (44,45):v[67]=31
        if arm in (46,47):v[46]=2
    return v
def fixture(arm,history):
    r=np.zeros((len(history)+1,2169),np.int32)
    for step,case in enumerate(history):
        q=r[step]
        old=q[2016:2144].reshape(8,16)
        if isinstance(case,tuple):
            depth,which=case
            old[:,8]=np.arange(8)-1;old[:,9]=np.arange(8);old[:7,12]=1
            for i in range(8):old[i,:i+1]=np.arange(i+1)
            tokens=np.arange(330,338);target=np.arange(220,228);target[0]=211
            if depth:tokens[depth]=100;target[depth]=which
            q[2160]=211;q[2168]=1
        else:
            old[:,8]=[-1,0,0,1,2,1,2,1]
            old[:,9]=[0,1,1,2,2,2,2,2]
            old[:,12]=[2,3,2,0,0,0,0,0]
            old[:,13]=[0,0,1,0,0,1,1,2]
            old[:,1]=[0,1,2,1,2,1,2,1];old[3:,2]=[3,4,5,6,7]
            first=100 if case==-1 else 333+8*step
            second=100 if case>0 else 334
            tokens=[330,first,second,390,391,392,393,394]
            target=[first,117 if case==-1 else 211+8*step,case if case>0 else 209,210,212,214,216,218]
            q[2160:2162]=target[:2];q[2168]=2
        old[:,10]=tokens;q[2144:2152]=target;q[2152:2160]=tokens
    r[-1,:112]=np.arange(100,212)
    r[-1,112:1904].view(np.float32)[0]=12; r[-1,1904:2016].view(np.float32)[0]=12
    if history:r[-1,2152]=r[-2,2159+r[-2,2168]]
    r[-1,2168]=1
    return r
def main():
    source=(DIR/'recent.cc').read_text().replace('results[3*t]=accepted;', 'results[3*t]=a[1].token;').replace('results[3*t+1]=mismatches;', 'results[3*t+1]=a[2].token;')
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        tmp=Path(tmp)
        f=tmp/'sample.cc';f.write_text(source)
        env=dict(os.environ,TMPDIR=str(tmp))
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-strict-aliasing','-fPIC','-shared',str(f),'-o',str(tmp/'sample.so')],check=True,env=env)
        sampler=C.CDLL(str(tmp/'sample.so'))
        sampler.replay.argtypes=lib.replay.argtypes;sampler.replay.restype=C.c_int
        def expect(arm,history,check):
            r=fixture(arm,history)
            n=len(r);v=parameter(arm)
            gold=np.zeros((n,7),dtype=np.int32)
            buf=np.empty((n,3),np.int32)
            assert not sampler.replay(n,r.ctypes.data,gold.ctypes.data,fit.ctypes.data,v.ctypes.data,buf.ctypes.data,None)
            assert tuple(buf[-1,:2])==(100,check),(arm,history,check,buf[-1,:2])
            print(arm,'ok')
        for script in ('benchs.py','benchr.py'):
            lines=(DIR.parents[1]/script).read_text().splitlines()
            for line in lines:
                if line.strip().startswith('expect('):exec(line.strip(),{'expect':expect})
if __name__=='__main__':main()
