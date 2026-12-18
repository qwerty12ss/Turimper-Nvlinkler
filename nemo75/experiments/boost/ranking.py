from batch.group import call,library
def rank_test(name='compact_rank',variants=range(4),cases=('rand','discrete','zeros','ties','heads'),sizes=(65536,131072,262144,524288),d=0):
    lib=C.CDLL(str(out/(name+'.so')))
    results=[]
    torch.manual_seed(75)
    with torch.cuda.device(d):
        for size in sizes:
            n=min(512,33554432//size)
            first=size-n-3
            x=torch.empty((n,size),device=d)
            ref=torch.empty((n,2048),dtype=torch.int32,device=d)
            got=torch.empty_like(ref)
            stats=torch.empty((n,),device=d,dtype=torch.int32)
            def run(j):
                if j<0:call(library("rank").batch_select,n,first,size,x,ref)
                else:call(lib.compact_select,j,n,first,size,x,got,stats)
            for case in cases:
                if case=='rand':x.normal_()
                if case=='discrete':x.random_(0,16).sub_(8.)
                if case=='zeros':x.zero_();x[:,::3]=-0.
                if case=='ties':x.normal_().clamp_(max=0.5)
                if case=='heads':
                    x.normal_().relu_()
                    for _ in range(3):x.addcmul_(torch.randn_like(x).relu_(),torch.randn((n,1),device=d))
                for j in [-1,*variants]:
                    run(j)
                    if j>=0:
                        assert torch.equal(got,ref),(name,d,size,case,j,(got!=ref).nonzero()[0])
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    timings=[]
                    for _ in range(3):
                        begin.record()
                        for _ in range(6):run(j)
                        end.record()
                        end.synchronize()
                        timings.append(begin.elapsed_time(end)/6)
                    a=stats.cpu().tolist() if j>=0 else []
                    results.append((size,case,j,round(sorted(timings)[1],4),sum(2048<=i<=3968 for i in a),n))
                print(size,case,*[(r[3],r[4])for r in results[-len(variants)-1:]],flush=True)
            del x
    (lab/(name+str(d)+'.json')).write_text(json.dumps(results))
    torch.cuda.empty_cache()
