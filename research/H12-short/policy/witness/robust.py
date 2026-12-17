from test import *
cp=C.CDLL(str(DIR/'robust.so'))
cp.replay.argtypes=lib.replay.argtypes;cp.replay.restype=C.c_int
def run(d,v):
    buf=np.empty((d.n,3),np.int32)
    assert not cp.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,v.ctypes.data,buf.ctypes.data,None)
    return buf
rows=[]
for arm,ref in ((3,P3),(10,P10)):
    for name in ['seo','scene','guide','jsonedit']:
        d=Task(name);a=predict(d,ref)
        for tag,k in [('raw',0),('same_length',12),('same_path',11),('same_tree',10)]:
            v=ref.copy();v[42:]=[1,6,0,0,k,1]
            r=run(d,v);b=r[:,0]
            if k==0:assert np.array_equal(b,predict(d,v))
            for split in (('train','inner') if name in ('seo','scene') else ('valid',)):
                mask=getattr(d,split);delta=(b-a)[mask]
                rows.append(dict(arm=arm,name=name,split=split,variant=tag,n=int(mask.sum()),old=int(a[mask].sum()),net=int(delta.sum()),wins=int((delta>0).sum()),loss=int((delta<0).sum()),gain=int(delta[delta>0].sum()),cost=int(-delta[delta<0].sum()),whole=int((r[mask,2]==7).sum()),same=int((r[mask,2]).sum()),total=7*int(mask.sum()),unmodified=int((r[mask,1]==0).sum())))
save('witness/robust.csv',rows)
for arm in (3,10):
    for tag in ('raw','same_length','same_path','same_tree'):
        r=[x for x in rows if x['arm']==arm and x['variant']==tag]
        print(arm,tag,*[x['net'] for x in r],sum(x['net'] for x in r[-2:]),round(sum(x['same'] for x in r)/sum(x['total'] for x in r)*100,2))
