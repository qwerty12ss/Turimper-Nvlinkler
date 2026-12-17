"""Sanity cases for tree topology, causal history and frontier-competitor gradients."""
import numpy as np
from pathlib import Path
import tempfile
import fitrank as F
def run():
    r=np.zeros((32,2169),dtype='i4')
    r[:,2168]=8
    for i in range(len(r)):
        start=16+8*i
        r[i,2152]=start
        r[i,2160:2168]=start+np.arange(1,9)
        for j in range(7):
            r[i,16*j:16*(j+1)]=start+j+1+np.arange(16)
            r[i,112+256*j:112+256*j+256].view('f4').reshape(16,16)[:,0]=16.
            r[i,1904+16*j:1904+16*j+16].view('f4')[0]=16.
            r[i,2153+j]=start+j+1
            r[i,2016+(j+1)*16+8:2016+(j+1)*16+11]=[j,j+1,start+j+1]
    F.fit=np.fromfile(F.FIT,'<f4')
    F.P=np.ones((512,256),dtype='f4')
    F.S=np.random.default_rng(42).standard_normal((512,256),dtype='f4')*.1
    F.W=np.ones((256,2048),dtype='f4')*.01
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        path=Path(tmp)
        r.tofile(path/'trace.raw')
        np.ones((len(r),7,2048),dtype='f2').tofile(path/'hidden.f16')
        t=F.Trace(path)
        assert np.all(t.orig==7) and np.all(t.errors==0) and np.all(t.baseline==7)
        t.gold[8,4]=t.gold[8,4]+1
        a,_,g=t.predict(train=1)
        assert a[8]==4 and np.isfinite(g).all() and np.abs(g[8]).sum()>0
        for k in (1,2):
            v=F.direction([t],k)
            assert np.isclose(np.linalg.norm(v.astype(np.float64)),1.)
            y,_,_=t.predict(F.W+v*.0001)
            assert len(y)==32
    print('K7 CPU tests passed')
if __name__=='__main__':run()

