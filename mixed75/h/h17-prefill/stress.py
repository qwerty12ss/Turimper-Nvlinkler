"""Run outside all timing loops. Exercise guards, reuse, exact retries, long recurrence."""
from final_test import *
import prefill75,h11qsa
assert __debug__
enable(3)
t.manual_seed(12741)
def check_scan():
    q,k0=[t.nn.functional.normalize(t.randn((1,4608,8,128),device='cuda'),dim=-1).half() for _ in range(2)]
    v=t.randn((1,4608,16,128),device='cuda').half()
    g=-.02*t.rand((1,4608,16),device='cuda')
    b=t.rand_like(g)
    g[:,1::3]=-0.
    b[:,::3]=0.
    v[:,::19]=-0.
    a=t.randn((1,16,128,128),device='cuda')*.15
    a[:,::2]=-0.
    state=a.clone()
    args=q,k0,v,g,b
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    def fast():return pp17.scan('gdn_forward',(*args,state,128**-.5),{})
    with t.cuda.stream(stream):
        for i in range(113):
            if i%7==0:
                v.normal_();b.uniform_()
            ref=pipeline14.gdn_forward(*args,a,128**-.5)
            res=fast()
            for u,w in zip(ref,res):
                assert t.equal(u.view(t.uint8),w.view(t.uint8))
            assert res[1].data_ptr()==state.data_ptr()
        assert t.isfinite(a).all()
        def decline():
            assert fast() is None
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):
            decline()
            t.add(a,1.,out=a)
        graph.replay()
    t.cuda.current_stream().wait_stream(stream)
    for cfg in ({},{'gdn14':'packed','q14':'00','prefill17':3},{'gdn14':'audit','q14':'01','prefill17':3}):
        pp17.begin(cfg);decline()
    enable(2);decline();enable(3)
    print('113 consecutive chunks, outputs and states exact, alternate stream, graph decline, guards PASS',flush=True)
def check_index(w,kind):
    n=(buf.numel()//w//16)*16
    q=t.randn(n,4,128,device='cuda',dtype=t.float16)
    if kind=='mixed':
        q[::9].zero_()
        q[1::9]*=0.001
        q[2::9].fill_(-1.)
        q[3::9]*=100
    if kind=='repeated':
        q[:]=q[0].clone()
    pg=table.view(1,-1)
    if kind=='repeated':pg=t.zeros_like(pg)
    vis=t.arange(n,device='cuda',dtype=t.int32)//4+w-1152
    vis[-1]=w
    ids=t.empty(n,512,device='cuda',dtype=t.int32)
    z=buf[:n*w].view(n,w)
    if w<49152:
        call(pre,q,k,pg,vis,z,n,w,kb,page,1,2)
        select9.choose(z,vis,ids)
    else:call(base,q,k,pg,vis,z,ids,m,n,w,kb,page,2)
    ref=ids.clone()
    def fast(key,order=2):
        return pp17.select(q,key,pg,vis,z,ids,m,order,49152,select9.choose)
    assert not fast(k,1)
    assert not fast(k.unsqueeze(2).expand(-1,-1,2,-1))
    enable(1);assert not fast(k);enable(3)
    for rep in range(5):
        ids.fill_(-9);z.fill_(float('nan'));m.fill_(0xef)
        assert fast(k.unsqueeze(2))
        assert t.equal(ids,ref),(w,kind,rep)
    print('top512',w,n,kind,'retry',int(m.view(t.int32)[3]) if w>=49152 else 'n/a','exact x5',flush=True)
check_scan()
for kind in ['mixed','repeated']:
    for w in [4608,16384,32256,49088,49152,49536,64512,130176,137216]:check_index(w,kind)
pp17.finish()
print('PASS')
