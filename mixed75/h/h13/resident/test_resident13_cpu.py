"""CPU-only control-flow test. Small labelled rows stand in for large FP8 planes.
Run: python test_resident13_cpu.py /path/to/H12-engine
"""
import contextlib, ctypes, io, json, os, random, sys
from pathlib import Path
from types import SimpleNamespace as NS
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
import resident13 as r
base = Path(sys.argv[1])
sys.path.insert(0,str(base))
import warm
r._stream = lambda: 0

def ints(ptr,n):
    return (ctypes.c_int32*n).from_address(ptr)

def fake_transfer(dst,src,width,ptr,n,stream):
    assert width == 4 and ptr%8 == 0
    d, s, pairs = ints(dst,256), ints(src,256), ints(ptr,n*2)
    for i in range(n):
        d[pairs[2*i]] = s[pairs[2*i+1]]
    return 0

def fake_audit(src,dst,width,ptr,n,err,stream):
    assert width == 4
    d, s, order = ints(dst,n), ints(src,256), ints(ptr,n)
    for i in range(n):
        if d[i]!=s[order[i]]:ints(err,1)[0]+=1
    return 0

def fake_compact(ptr,plan,n,width,stream):
    assert width == 4
    offsets = ints(plan,n+1)
    src, words = ints(ptr,6912), ints(plan,offsets[-1])
    for i in range(n):
        chain = words[offsets[i]:offsets[i+1]]
        keep = src[chain[0]]
        for x,y in zip(chain,chain[1:]):
            src[x] = keep if y == chain[0] else src[y]
    return 0

def make(rank):
    read=lambda name: json.loads((base/'state'/f'{name}{rank}.json').read_text())
    pre,dec=read('prelayout'),read('layout')
    count=sum(dec['cap'])
    assert count==6912
    i32=lambda data: torch.tensor(data,dtype=torch.int32)
    rows=lambda: torch.empty((256,1), dtype=torch.int32)
    p=NS(ready=False,rank=rank,pool=[torch.empty((count,1),dtype=torch.int32) for _ in range(2)],
         meta=torch.zeros((40,8192),dtype=torch.uint8),slots=count,stage=None,helper=None,
         layout=dec,scales={},prefill={},order={},decode={},offset={},banks={},
         plane_tmp=torch.empty(1024,dtype=torch.uint8),stamp=[NS(record=lambda: None)]*2)
    h=p.hot=NS(full=0,live=False,adaptive=False,split=False,order=i32(pre['order']),
               inv=i32(pre['order']).argsort(1),cap=pre['cap'],lib=NS(_handle=2),gemm={},
               backup=rows(),work=rows(),counts=rows(),chunks=1,calls=[1]*40)
    b=NS(active=False,calls=0,index=0,views=[rows(),rows()],head=rows(),pin=rows())
    p.errors=torch.zeros(5,dtype=torch.int32)
    source=[{} for _ in range(40)]
    off=idx=0
    for l,n in enumerate(dec['cap']):
        p.order[l]=i32(dec['seed'][l])
        p.offset[l]=off-min(off,count-256)
        p.decode[l]=[t[off:off+n] for t in p.pool]
        off+=n
        p.banks[l]={k:(torch.arange(256,dtype=torch.int32)+l*1000+j*100000).view(-1,1)
                    for j,k in enumerate(r._WEIGHTS+r._SCALES)}
        for k in r._SCALES:p.scales[l,k]=p.banks[l][k].clone()
        if l:
            h.gemm[l]=[t[idx:idx+256] for t in p.pool]
            source[l]={e:idx+i for i,e in enumerate(h.order[l,:h.cap[l]].tolist())}
            idx+=h.cap[l]
    p.npath,plan=warm.paths(dec,source)
    p.plan=i32(plan)
    def fill(p):
        for dst,src in zip(p.decode[0],p.prefill[0]):dst.copy_(src[p.order[0].long()])
    p.transfer=NS(lib=NS(transfer=fake_transfer),fill=fill)
    def reset(stream):
        p.meta.fill_(255);return 0
    def set_seed(l,ptr,stream):
        tab=p.meta.view(torch.int32)[l]
        for i,e in enumerate(ints(ptr,dec['cap'][l])):
            tab[e]=i;tab[256+i]=e
        return 0
    p.lib=NS(_name=str(Path((base/'runtime').read_text().strip())/'libstage.so'),
             _handle=1,compact=fake_compact,set_seed=set_seed,reset_tables=reset,
             verify_tables=lambda *a:0)
    def restore(weights=False):
        for (l,k),src in p.scales.items():p.banks[l][k].copy_(src)
        reset(0)
    def enterborrow():
        for dst,k in zip(b.views,r._WEIGHTS):dst.copy_(p.banks[0][k])
        p.prefill[0]=b.views;b.active=True
    def enterhot():
        for l,dsts in h.gemm.items():
            n=h.cap[l]
            for dst,k in zip(dsts,r._WEIGHTS):dst[:n].copy_(p.banks[l][k][h.order[l,:n].long()])
            r._gather(p,l,h.order[l])
        h.live=True
    def endhot():
        h.live=False
        restore()
    def seed():
        r._compact(p,p.plan.data_ptr(),p.npath,0)
        fill(p)
        for l,order in p.order.items():
            for k in r._SCALES:
                t=p.banks[l][k];start=p.offset[l];t[start:start+len(order)].copy_(t[order.long()])
            set_seed(l,order.data_ptr(),0)
        p.ready=True
    p.restore=restore;b.enter=enterborrow;h.enter=enterhot;h.end=endhot;p.seed=seed
    s=p._resident13=r._State(p,b)
    assert s.supported
    s.audit=fake_audit;s.post_gpu=i32(s.post)
    return p,b

def finish(p,b):
    b.active=p.ready=p.hot.live=False
    p.prefill.pop(0)
    for t in b.views:t.fill_(-9)

def evict(p,rng):
    # independent random slot histories for every request and rank
    p.lib.reset_tables(0)
    for l,n in enumerate(p.layout['cap']):
        live=torch.tensor(rng.sample(p.hot.order[l,:p.hot.cap[l]].tolist(),n),dtype=torch.int32)
        p.lib.set_seed(l,live.data_ptr(),0)
        for dst,k in zip(p.decode[l],r._WEIGHTS):dst.copy_(p.banks[l][k][live.long()])
        for k in r._SCALES:
            t=p.banks[l][k];start=p.offset[l]
            t[start:start+n].copy_(p.scales[l,k][live.long()])

for rank in (0,1):
    p,b=make(rank)
    rng=random.Random(67+rank)
    passed=0
    with contextlib.redirect_stdout(io.StringIO()):
        for i,mode in enumerate([0,1,2,1,4,0,2,3]*4):
            expect=bool(mode)
            if i==4:r.invalidate(p);expect=False
            if i==11:p.meta.view(torch.int32)[4,256]=-1;expect=False
            if i==17:p.meta.view(torch.int32)[5,257]=p.meta.view(torch.int32)[5,258];expect=False
            if i==19:p.meta.view(torch.int32)[4,1]=-2;expect=False
            if i==20:
                assert r.begin(p,b,2,True)
                finish(p,b) # cancellation before seed
                expect=False
            assert r.begin(p,b,mode,True) == expect,(rank,i)
            assert b.active and p.hot.live and not p._resident13.valid
            r.end(p)
            r.seed(p)
            assert p.ready and p._resident13.valid and not p.hot.live
            evict(p,rng)
            finish(p,b)
            passed+=1
        assert r.begin(p,b,2,True)
        p.hot.gemm[3][0][9]^=1
        try:r._verify(p,p._resident13,False)
        except RuntimeError as err:assert 'mismatched' in str(err)
        else:raise AssertionError('tampered weight not detected')
        p.hot.gemm[3][0][9]^=1
        r.end(p);r.seed(p)
        p.banks[39][r._SCALES[1]][1]^=1  # inactive offset guard
        try:r._verify(p,p._resident13,True)
        except RuntimeError as err:assert 'mismatched' in str(err)
        else:raise AssertionError('tampered inactive scale not detected')
    print(f'rank {rank}: {passed} CPU requests incl. cancellation, invalidation, 3 bad tables, 2 bit corruptions detected')
