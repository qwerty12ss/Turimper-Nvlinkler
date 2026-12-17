"""Independent route windows for short round four. Anchored to arithmetic W13 and grouped W2."""
from campaign import *
import campaign as C
CONTROL=Step(grouped=41610)
def cases4():
    ids=json.loads((ROOT/'qwen4-fp8-sm75-tp2/mixed75/mask30.json').read_text())
    fmt=np.zeros((40,256),dtype=bool)
    for i,mask in enumerate(ids):fmt[i,mask]=True
    assert fmt.sum()==3072
    for context in (128,256,512):
        f=PERF/f'tp2-sm75-1213/T{context}/routes.npy'
        arr=np.load(f,mmap_mode='r')
        assert arr.shape[1:]==(40,8,8)
        q=np.sort(arr[:,1:39].reshape(len(arr),38,64),axis=-1)
        n=1+(q[:,:,1:]!=q[:,:,:-1]).sum(2)
        by=np.argsort(n.sum(1),kind='stable')
        for quantile in (10,40,90):
            window=int(by[len(arr)*quantile//100])
            routes=[]
            rng=np.random.default_rng(context*100+quantile)
            for layer in range(1,39):
                raw=arr[window,layer].astype('i4').reshape(-1)
                assert all(len(set(row))==8 for row in raw.reshape(8,8))
                uniq=np.unique(raw)
                nv=uniq[fmt[layer,uniq]]
                fp=uniq[~fmt[layer,uniq]]
                # The actual rank-local buffers are from layer 20. Preserve all original route IDs,
                # formats, duplicates and relative ordering. Physical slot numbers are pseudorandom.
                table=np.full(256,-1,dtype='i4')
                table[nv]=rng.choice(81,len(nv),replace=False)
                slots=np.zeros(256,dtype='i4')
                slots[fp]=rng.choice(160,len(fp),replace=False)
                backup=int(fp[0]) if len(fp) else int(np.flatnonzero(table<0)[0])
                assert len(uniq)==n[window,layer-1]
                routes.append((raw,table,slots[raw],backup,len(fp),len(nv)))
            yield context*100+quantile,routes,dict(k=context,percentile=quantile,window=window,unique=int(n[window].sum()),
                 n8=sum(r[4] for r in routes),n4=sum(r[5] for r in routes))

def begin(out):
    for line in (BASE/'combine-results/pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (BASE/name).resolve().is_relative_to(BASE)
        assert sig==sha(BASE/name)
    choice=json.loads((BASE/'combine-results/choice.json').read_text())
    assert choice['scores'][choice['selected']]['config']['grouped']==41610
    C.init_campaign(out,True)
    C.STAGE=(12810,25640,51290)
    C.cross.cases=cases4
    print('Actual reference for every following comparison',CONTROL,'eliminating W2 intermediate',flush=True)
def contest(out,vs,call,group):
    assert vs[0]==CONTROL and len({v.name for v in vs})==len(vs)
    C.edges(vs,out,call)
    order,by=C.screen(vs,out,call,rounds=9)
    best=[CONTROL]+order[:2]
    for category in sorted(set(group(v) for v in order)):
        v=next(x for x in order if group(x)==category)
        if v not in best:best.append(v)
    return C.final(best,out,call)
def choice13(so,sym):
    return op(so,sym,[P]*3+[I]+[P]*9+[I,P])
