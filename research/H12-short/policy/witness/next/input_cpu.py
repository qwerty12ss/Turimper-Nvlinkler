from prompt import *
core=C.CDLL(str(DIR/'input.so'))
core.replay.argtypes=[C.c_int]+[C.c_void_p]*8+[C.c_int];core.replay.restype=C.c_int
def feed(d,opt,adj=None,diag=False):
    buf=np.empty((d.n,3),np.int32)
    info=np.full((d.n,7,24),-1,np.float32) if diag else None
    ids=d.prompt
    assert ids.dtype==np.int32 and ids.flags.c_contiguous
    assert not core.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,info.ctypes.data if diag else None,adj.ctypes.data if adj is not None else None,ids.ctypes.data,len(ids))
    if diag:return buf[:,0],info
    return buf[:,0]
def task(name):
    d=Task(name);d.prompt=input_tokens(name)
    return d
def quick():
    train=[task(k) for k in ('seo','scene')]
    arm=40;ref=policy(arm)
    base=[predict(d,ref) for d in train]
    for d,b in zip(train,base):assert np.array_equal(b,feed(d,ref))
    rows=[]
    for limit in [512]:
        for unique in (0,1):
            for minimum in (2,4):
                for gate in (0,1,2,3,4,5,6,7):
                    for gain in (2,4,6):
                        for injection in (-2,0,2):
                            opt=ref.copy();cfg=[limit,0,unique,minimum,gate,gain,injection]
                            opt[78:78+len(cfg)]=cfg
                            trial=[feed(d,opt) for d in train]
                            rows.append(evaluate(train,base,trial,'_'.join(map(str,cfg))))
    save('witness/next/input-tune.csv',rows)
    for x in sorted(rows,key=lambda y:-(y['train_mean']+y['train_min']))[:10]:
        print(*x.values())
    print('Train + inner')
    for x in sorted(rows,key=lambda y:-y['train'])[:10]:print(*x.values())
if __name__=='__main__':quick()
