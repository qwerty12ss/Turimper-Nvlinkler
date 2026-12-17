from input_cpu import *
clib=C.CDLL(str(DIR/'span.so'))
clib.replay.argtypes=core.replay.argtypes;clib.replay.restype=C.c_int
def linked(d,opt,diag=False):
    buf=np.empty((d.n,3),np.int32)
    info=np.full((d.n,7,24),-1,np.float32) if diag else None
    ids=d.prompt if hasattr(d,'prompt') else np.zeros(0,dtype=np.int32)
    assert not clib.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,info.ctypes.data if diag else None,None,ids.ctypes.data,len(ids))
    if diag:return buf[:,0],info
    return buf[:,0]
def screen(train,base,configs):
    outputs=[feed(d,base) for d in train]
    for b,d in zip(outputs,train):assert np.array_equal(b,linked(d,base))
    rows=[]
    for cfg in configs:
        v=base.copy();v[87:87+len(cfg)]=cfg
        q=[linked(d,v) for d in train]
        rows.append(evaluate(train,outputs,q,'_'.join(map(str,cfg))))
    return rows
if __name__=='__main__':
    data=[task(n) for n in ('seo','scene')]
    cfg=[]
    for kind in (7,8,9,10,11):
        for cap in (1,4,8):
            for source in (0,1,2):
                for gate in (1,3):
                    for gain,add in ((2,-2),(3,0),(2,31),(4,31)):
                        if add!=31 and kind in (8,9):continue
                        cfg.append([kind,gate,gain,add,1,cap,source])
    rows=screen(data,policy(40),cfg)
    save('witness/next/span.csv',rows)
    for k in (7,8,9,10,11):
        a=[x for x in rows if x['name'].startswith(str(k)+'_')]
        for x in sorted(a,key=lambda y:-(y['train_mean']+y['train_min']))[:2]:print(*x.values())
    print('positive')
    a=[x for x in rows if min(x[k] for k in ('train_seo','train_scene','inner_seo','inner_scene'))>=0]
    for x in sorted(a,key=lambda y:-y['train']-y['inner'])[:10]:print(*x.values())