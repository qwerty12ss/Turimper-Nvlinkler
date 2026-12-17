"""Non-serving prototype. No model loads, HTTP calls or persistence of the input."""
from array import array
import csv,hashlib,os,pickle,random,statistics,sys,time
from pathlib import Path
import payload15
assert sys.version_info[:2]==(3,12) and pickle.HIGHEST_PROTOCOL==5
def control(p,ids,extra):
    return pickle.dumps((p,tuple(ids),extra),protocol=pickle.HIGHEST_PROTOCOL)
def boundary():
    rand=random.Random(15)
    p=bytes(range(32))
    y=array('i',[0,255,256,65535,65536,248319]*384)
    assert payload15.payload(p,y,None)==control(p,y,None)
    for x in (-1,248320,2**31-1):
        ids=y[:]
        ids[-1]=x
        assert payload15.payload(p,ids,None) is None
    for bad in [(p,y[:-1],None),(p,y,()),(p[:-1],y,None),(p,list(y),None),(p,array('I',y),None)]:
        assert payload15.payload(*bad) is None
    for i in range(256):
        ids=array('i',(rand.randrange(248320) for _ in range(2304)))
        parent=rand.randbytes(32)
        assert payload15.payload(parent,ids,None)==control(parent,ids,None)
    print('Boundary and randomized checks passed')
def experiment(tokens,img,k):
    blocks=len(tokens)//2304
    first=img//2304
    last=(img+1023)//2304
    # Deliberately keep first/MM blocks on Python. These metadata fixtures
    # represent non-None extra keys and are not an APC integration test.
    keys={0:(('cache_salt','test-scope'),)}
    for j in range(first,last+1):
        keys[j]=('apc13-mm-v1',('test-media',img),j)
    def digest(native,verify=False):
        parent=bytes(32)
        chain=[]
        for i in range(blocks):
            ids=array.__getitem__(tokens,slice(i*2304,(i+1)*2304))
            extra=keys.get(i)
            val=payload15.payload(parent,ids,extra) if native else None
            if val is None:
                if verify:assert extra is not None
                val=control(parent,ids,extra)
            if verify:assert val==control(parent,ids,extra)
            parent=hashlib.sha256(val).digest()
            chain.append(parent)
        return chain
    base=digest(False)
    assert digest(True,True)==base
    rows=[]
    for i in range(20):
        ms={}
        for native in ((False,True) if i%2==0 else (True,False)):
            t=time.perf_counter_ns()
            hashes=digest(native)
            ms[native]=(time.perf_counter_ns()-t)/1e6
            assert hashes==base
        rows.append(dict(k=k,pair=i+1,blocks=blocks,native_blocks=blocks-len(keys),
                         python_ms=ms[False],native_ms=ms[True],saved_ms=ms[False]-ms[True]))
    print('CPU',k,blocks,blocks-len(keys),*[round(statistics.median(r[c] for r in rows),3)
        for c in ('python_ms','native_ms','saved_ms')])
    return rows
if __name__=='__main__':
    boundary()
    if len(sys.argv)==1:sys.exit()
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
    from exact import I,data_at,Case,jobs
    rows=[]
    for k in (128,256,512):
        data=data_at(k)
        test=Case("fox","F",jobs["fox"])
        tok=I.mat.encoding()
        tokens=tok.encode_ordinary(data.post)
        n=len(tokens)
        for step in range(12):
            values=data.render(test)[0]
            error=k*1024-len(values)
            if not error:break
            n+=error
            data.post=tok.decode((tokens+tokens[:400])[:n],errors="ignore")
        assert len(values)==k*1024 and values.count(data.img)==1024
        rows.extend(experiment(array('i',values),values.index(data.img),k))
    with Path(sys.argv[2]).open('w') as f:
        w=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
