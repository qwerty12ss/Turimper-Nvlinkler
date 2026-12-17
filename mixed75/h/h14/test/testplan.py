import ctypes as C,json,sys,random,numpy as np
from pathlib import Path
src=Path(sys.argv[1])
data=lambda k:json.loads((src/k).read_text())
f=C.CDLL(str(src/'route14.so')).plan14
f.argtypes=[C.c_void_p]*7;f.restype=C.c_int
rng=random.Random(1416)
for rank in range(2):
    dec=data(f'state/layout{rank}.json')
    prec=data(f'state/prelayout{rank}.json')
    args=[np.full((40,512),-1,dtype='i4'),np.array(dec['cap'],'i4'),np.array(prec['order'],'i4'),np.array(prec['cap'],'i4'),np.concatenate(dec['seed']).astype('i4'),np.zeros((40,1792),'i4'),np.zeros((40,4),'i4')]
    def run():return f(*(x.ctypes.data for x in args))
    meta,caps,order,pre_n,_,out,info=args
    assert run()==0
    for j in range(84):
        meta.fill(-1)
        for l,n in enumerate(caps):
            row=order[l,:pre_n[l]].tolist()
            live=dec['seed'][l] if j==0 else rng.sample(row,n)
            meta[l,256:256+n]=live
            meta[l,live]=range(n)
        assert run()==1 and sum(info[:,1])==256
        for l,n in enumerate(caps):
            row=out[l];off=28 if l==39 else 0
            extra,missing,paths,changed=info[l]
            view=[-1]*256
            view[off:off+n]=meta[l,256:256+n]
            for a,b in row[768:768+2*missing].reshape(-1,2):
                assert view[a]==-1
                view[a]=b
            assert np.array_equal(row[:256][row[256:512]],np.arange(256))
            assert all(e==-1 or row[i]==e for i,e in enumerate(view))
            assert sorted(set(view)-{-1})==sorted(order[l,:pre_n[l]])
            end=np.arange(256)
            end[off:off+n]=dec['seed'][l]
            assert np.array_equal(row[row[512:768]],end)
            seq=row[832:]
            used=set()
            for at in range(paths):
                chain=seq[seq[at]:seq[at+1]]
                assert used.isdisjoint(chain)
                used.update(chain)
                snapshot=view[chain[0]]
                for i,k in zip(chain,chain[1:]):view[i]=snapshot if k==chain[0] else view[k]
            assert view[off:off+n]==dec['seed'][l]
        meta[0,256]=meta[0,257]
        assert run()==0
print('168 layouts, 6720 permutations of rows/scales, invalid metadata rejection PASS')
