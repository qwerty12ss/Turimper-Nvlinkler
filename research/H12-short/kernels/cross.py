"""MoE cold-footprint test. Rotate three real rank-local weight arenas over 38 real archived routing patterns.
Activations, probabilities and weights are borrowed from layer 20. This is a timing probe, not model inference."""
from bench import *
import bench as B
import sys
import dataclasses
def cases():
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
        for quantile in (20,50,80):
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

def bundle(route,banks):
    out=[]
    for i,(ids,fmt,mapping,backup,_,__) in enumerate(route):
        d,offset,_=banks[i%3];assert offset==0
        data=d[:]
        data[0],data[2],data[3]=[torch.from_numpy(a).cuda() for a in (ids,fmt,mapping)]
        out.append((data,0,backup))
    return out

def snapshots(streams):
    banks={}
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            banks[r]=[B.load(src.split('-')[1],r) for src in ORDER]
    return banks

def measure(streams,banks,vs,call,verifyfn,output,rounds=13):
    base=[]
    def chained(x,y,stt,v,part,trace=False):
        for d in x:call(d,y,stt,v,part,trace)
    B.run=chained
    tests=list(cases())
    checks=[];timing=[]
    for k,route,meta in tests:
        c=B.Pair.__new__(B.Pair);c.k=k;c.streams=streams;c.data={};c.out={}
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                x=c.data[r]=bundle(route,banks[r])
                for v in vs:c.out[r,v.name]=B.alloc()
                for z in x:
                    for v in vs:
                        b=c.out[r,v.name];call(z,b,s.cuda_stream,v,'full',True)
                        verifyfn(c.out[r,'H11K'],b)
                for v in vs:
                    checks.append(dict(**meta,gpu=r+3,variant=v.name,bitdiff=0))
        csvfile(output/'checks.csv',checks)
        timing.extend(c.test(vs,'full',rounds,1,1,10991,'verify'))
        csvfile(output/'raw.csv',timing)
        print(k,meta['unique'],meta['n4'],'bitdiff 0',flush=True)
    stats=summary(timing);csvfile(output/'summary.csv',stats)
    for v in vs[1:]:
        obs=[a for a in stats if a['variant']==v.name]
        d=[a['saved_us'] for a in obs]
        print(v.name,'med',round(st.median(d),3),'min',round(min(d),3),'positive',sum(a>0 for a in d),
              'wins',sum(a['wins'] for a in obs),'/',len(obs)*rounds,flush=True)
    return stats

if __name__=='__main__':
    s=init('mem')
    v=[Variant(),Variant('mask',0,0,22128),Variant('cache',3,6,0),
       Variant('both',3,6,22128),Variant('prefetch',3,5,22128),Variant('w2_only',0,6,22128)]
    measure(s,snapshots(s),v,B.run,B.verify,Path(sys.argv[1]))
